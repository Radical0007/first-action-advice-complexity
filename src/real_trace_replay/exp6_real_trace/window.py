"""Sparse L1 projection and rolling LPs for observed, staggered session windows."""
from time import perf_counter

import numpy as np
from scipy import sparse

from common.control import (ROLL_METHODS, action_error, baseline, fix_total, fourclass)
from common.io import require
from common.transport import RESIDUAL_TOL, solve


class WindowLP:
    def __init__(self, capacities):
        self.n, self.slots = capacities.shape
        self.capacities = capacities
        self.online = capacities.sum(axis=0)
        self.row, self.col = np.nonzero(capacities > 0)
        self.size = len(self.row)
        edge = np.arange(self.size)
        self.rows = sparse.csr_matrix((np.ones(self.size), (self.row, edge)), shape=(self.n, self.size))
        self.cols = sparse.csr_matrix((np.ones(self.size), (self.col, edge)),
                                      shape=(self.slots, self.size))
        self.maxima = capacities[self.row, self.col]
        self.bounds = np.column_stack((np.zeros(self.size), self.maxima))
        self.peak_eq = sparse.hstack((self.rows, sparse.csr_matrix((self.n, 1))), format="csr")
        self.peak_ub = sparse.hstack((sparse.vstack((self.cols, -self.cols)),
                                     -np.tile(self.online, 2)[:, None]), format="csr")
        self.peak_c = np.r_[np.zeros(self.size), 1.]
        self.peak_bounds = np.vstack((self.bounds, [[0, None]]))

    def project(self, demand, shape, p0=None):
        """Minimum L1 deviation. Save the projected curve and its complete primal."""
        future = slice(0 if p0 is None else 1, self.slots)
        desired = np.zeros(self.slots)
        if p0 is not None:
            desired[0] = p0
        total = demand.sum() - (p0 if p0 is not None else 0.)
        desired[future] = shape[future] * total / shape[future].sum()
        count = len(desired[future])
        row_eq = self.rows if p0 is None else sparse.vstack((self.rows, self.cols[0]), format="csr")
        eq = sparse.hstack((row_eq, sparse.csr_matrix((row_eq.shape[0], count))), format="csr")
        b_eq = demand if p0 is None else np.r_[demand, p0]
        col = self.cols[future]
        ub = sparse.hstack((sparse.vstack((col, -col)), -sparse.vstack((sparse.eye(count), sparse.eye(count)))),
                           format="csr")
        b_ub = np.r_[desired[future], -desired[future]]
        result = solve(np.r_[np.zeros(self.size), np.ones(count)], bounds=np.vstack(
            (self.bounds, np.tile([[0, None]], (count, 1)))), A_eq=eq, b_eq=b_eq, A_ub=ub, b_ub=b_ub)
        require(result.success, ("real shape projection LP", result.status, result.message))
        x = result.x[:self.size]
        p = self.cols @ x
        row_residual = max(np.max(np.abs(self.rows @ x - demand), initial=0),
                           np.max(-x, initial=0), np.max(x - self.maxima, initial=0))
        residual = max(row_residual, abs(p[0] - p0) if p0 is not None else 0.)
        gap = abs(np.abs(p[future] - desired[future]).sum() - result.fun)
        require(residual < RESIDUAL_TOL and gap < RESIDUAL_TOL,
                ("real projection primal residual", residual, gap))
        if p0 is not None:
            p[0] = p0
        plan = np.zeros_like(self.capacities)
        plan[self.row, self.col] = x
        return p, plan, desired, float(result.fun), float(residual)

    def minimax(self, energy, target):
        if not self.size:
            require(np.max(np.abs(energy), initial=0) < RESIDUAL_TOL
                    and np.max(np.abs(target), initial=0) < RESIDUAL_TOL, "empty dynamic tail")
            return 0.
        result = solve(self.peak_c, bounds=self.peak_bounds, A_eq=self.peak_eq,
                       b_eq=energy, A_ub=self.peak_ub, b_ub=np.r_[target, -target])
        require(result.success, ("dynamic minimax LP", result.status, result.message))
        x, eps = result.x[:-1], result.x[-1]
        violation = max(np.max(np.abs(self.rows @ x - energy), initial=0),
                        np.max(-x, initial=0), np.max(x - self.maxima, initial=0),
                        np.max(np.abs(self.cols @ x - target) - eps * self.online, initial=0))
        require(violation < RESIDUAL_TOL, ("dynamic minimax primal residual", float(violation)))
        return float(eps)


def bounded_projection(vector, lo, hi, total):
    if total <= lo.sum() + 1e-13:
        return lo.copy()
    if total >= hi.sum() - 1e-13:
        return hi.copy()
    knots = np.r_[lo - vector, hi - vector]
    change = np.r_[np.ones(len(lo)), -np.ones(len(lo))]
    order = np.argsort(knots, kind="stable")
    knots = knots[order]
    slopes = np.cumsum(change[order])
    sums = np.r_[lo.sum(), lo.sum() + np.cumsum(np.diff(knots) * slopes[:-1])]
    index = min(len(knots) - 2, int(np.searchsorted(sums, total, side="right")) - 1)
    level = knots[index] + (total - sums[index]) / max(slopes[index], 1)
    return fix_total(vector + level, total, lo, hi)


def dynamic_rollout(capacities, demand, target, nominal, methods=ROLL_METHODS):
    """Decode from current sessions. The advice encoder sees the known replay arrivals."""
    n, horizon = capacities.shape
    rest = np.broadcast_to(demand, (len(methods), n)).copy()
    plans = np.zeros((len(methods), n, horizon))
    error = np.zeros((len(methods), horizon))
    elapsed = np.zeros(len(methods))
    slots = (capacities > 0).sum(axis=0)
    end = horizon - 1 - (capacities > 0)[:, ::-1].argmax(axis=1)
    max_physical = 0.
    checks = 0
    for t in range(horizon):
        live = capacities[:, t] > 0
        if not live.any():
            continue
        cap = capacities[live, t]
        usable = capacities[live, t + 1:].sum(axis=1)
        now_end = end[live] - t
        tail = WindowLP(capacities[:, t + 1:])
        rated_now = np.full(len(cap), nominal)
        for i, (method, bits) in enumerate(methods):
            time_before = perf_counter()
            d = rest[i, live]
            lo, hi = np.maximum(0., d - usable), np.minimum(cap, d)
            p = float(np.clip(target[t], lo.sum(), hi.sum()))
            if bits == 0:
                action = baseline(method, rated_now, now_end, d, p, (lo, hi))
            else:
                public_table = fourclass(rated_now, now_end, d, p, bits)
                candidates = np.stack([bounded_projection(x, lo, hi, p) for x in public_table])
                if t + 1 < horizon and len(candidates) > 1:
                    score = []
                    for candidate in candidates:
                        r = rest[i].copy()
                        r[live] = np.maximum(0., d - candidate)
                        score.append(tail.minimax(r, target[t + 1:]))
                        checks += 1
                    action = candidates[np.argmin(score)]
                else:
                    action = candidates[0]
            elapsed[i] += perf_counter() - time_before
            violation = action_error(action, p, lo, hi)
            require(violation < RESIDUAL_TOL, ("dynamic current step infeasible", t, method, bits, violation))
            max_physical = max(max_physical, violation)
            plans[i, live, t] = action
            rest[i, live] = np.maximum(0., d - action)
            error[i, t] = abs(action.sum() - target[t]) / cap.sum()
        require(np.max(np.abs(rest[:, end == t]), initial=0) < RESIDUAL_TOL, "dynamic departure balance")
    physical = float(np.max(np.abs(plans.sum(axis=2) - demand)))
    require(physical < RESIDUAL_TOL and np.max(plans - capacities) < RESIDUAL_TOL,
            ("dynamic full energy delivery", physical))
    return error, plans, elapsed, {"delivery_residual": physical, "action_residual": max_physical,
                                    "active_slots": int(np.count_nonzero(slots)),
                                    "minimax_lp_checks": checks}
