"""Sparse HiGHS transportation LPs and the time-subset solution of their projection."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


RESIDUAL_TOL = 1e-9
HIGHS_OPTIONS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def solve(c, *, bounds, A_eq=None, b_eq=None, A_ub=None, b_ub=None):
    return linprog(c, bounds=bounds, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub,
                   method="highs", options=HIGHS_OPTIONS)


@dataclass
class Transport:
    caps: np.ndarray
    ends: np.ndarray
    horizon: int = None

    def __post_init__(self):
        self.n = len(self.caps)
        if self.horizon is None:
            self.horizon = int(max(self.ends, default=0))
        live = self.ends[:, None] >= np.arange(1, self.horizon + 1)
        self.online = self.caps @ live
        self.active = self.caps[:, None] * live
        self.row, self.col = np.nonzero(live)
        self.size = len(self.row)
        edge = np.arange(self.size)
        ones = np.ones(self.size)
        self.rows = sparse.csr_matrix((ones, (self.row, edge)), shape=(self.n, self.size))
        self.cols = sparse.csr_matrix((ones, (self.col, edge)), shape=(self.horizon, self.size))
        self.eq = sparse.vstack((self.rows, self.cols), format="csr")
        self.ub = sparse.vstack((self.cols, -self.cols), format="csr")
        self.bounds = np.column_stack((np.zeros(self.size), self.caps[self.row]))
        self.objective = np.zeros(self.size)
        self.end_groups = [(int(end), self.ends == end) for end in np.unique(self.ends) if end > 0]

    def bands(self, profiles, epsilon):
        return np.maximum(0, profiles - epsilon * self.online), np.minimum(
            self.online, profiles + epsilon * self.online)

    def primal(self, residual, target, epsilon):
        """Solve and explicitly test the returned sparse-LP plan in physical units."""
        lower, upper = self.bands(target, epsilon)
        if self.size == 0:
            error = max(np.max(np.abs(residual), initial=0), np.max(lower, initial=0))
            return (np.empty(0), float(error)) if error < RESIDUAL_TOL else (None, float(error))
        if epsilon == 0:
            result = solve(self.objective, bounds=self.bounds, A_eq=self.eq,
                           b_eq=np.r_[residual, target])
        else:
            result = solve(self.objective, bounds=self.bounds, A_eq=self.rows, b_eq=residual,
                           A_ub=self.ub, b_ub=np.r_[upper, -lower])
        if result.status == 2:
            return None, None
        if not result.success:
            raise ArithmeticError(("transport LP", result.status, result.message))
        aggregate = self.cols @ result.x
        error = max(np.max(np.abs(self.rows @ result.x - residual), initial=0),
                    np.max(-result.x, initial=0),
                    np.max(result.x - self.bounds[:, 1], initial=0),
                    np.max(aggregate - upper, initial=0), np.max(lower - aggregate, initial=0))
        if error >= RESIDUAL_TOL:
            raise ArithmeticError(("transport explicit primal residual", float(error)))
        return result.x, float(error)

    def joint(self, demands, p0, profiles, epsilon):
        """A common first action with one independent tail LP per target."""
        count = len(profiles)
        coupled = sparse.vstack([sparse.eye(self.n, format="csr")] * count, format="csr")
        block_rows = sparse.kron(sparse.eye(count), self.rows, format="csr")
        top = sparse.hstack((coupled, block_rows), format="csr")
        total = sparse.csr_matrix(np.r_[np.ones(self.n), np.zeros(count * self.size)][None])
        eq = sparse.vstack((top, total), format="csr")
        lower, upper = self.bands(profiles, epsilon)
        if epsilon == 0:
            block_cols = sparse.kron(sparse.eye(count), self.cols, format="csr")
            tail = sparse.hstack((sparse.csr_matrix((count * self.horizon, self.n)), block_cols))
            eq = sparse.vstack((eq, tail), format="csr")
            b_eq, ub, b_ub = np.r_[np.tile(demands, count), p0, profiles.ravel()], None, None
        else:
            block_cols = sparse.kron(sparse.eye(count), self.ub, format="csr")
            ub = sparse.hstack((sparse.csr_matrix((2 * count * self.horizon, self.n)), block_cols),
                               format="csr")
            b_eq = np.r_[np.tile(demands, count), p0]
            b_ub = np.concatenate((upper, -lower), axis=1).ravel()
        bounds = np.vstack((np.column_stack((np.zeros(self.n), self.caps)),
                            np.tile(self.bounds, (count, 1))))
        result = solve(np.zeros(len(bounds)), bounds=bounds, A_eq=eq, b_eq=b_eq, A_ub=ub, b_ub=b_ub)
        if result.status == 2:
            return None
        if not result.success:
            raise ArithmeticError(("joint transport LP", result.status, result.message))
        error = max(np.max(np.abs(eq @ result.x - b_eq), initial=0),
                    np.max(-result.x, initial=0), np.max(result.x - bounds[:, 1], initial=0))
        if ub is not None:
            error = max(error, np.max(ub @ result.x - b_ub, initial=0))
        if error >= RESIDUAL_TOL:
            raise ArithmeticError(("joint transport explicit primal residual", float(error)))
        return result.x[:self.n]

    def direct_minimax(self, residual, target):
        """Reference sparse primal LP for the projected solver below."""
        if self.size == 0:
            return 0.0
        eq = sparse.hstack((self.rows, sparse.csr_matrix((self.n, 1))), format="csr")
        ub = sparse.hstack((self.ub, -np.tile(self.online, 2)[:, None]), format="csr")
        result = solve(np.r_[self.objective, 1], bounds=np.vstack((self.bounds, [[0, None]])),
                       A_eq=eq, b_eq=residual, A_ub=ub, b_ub=np.r_[target, -target])
        if not result.success:
            raise ArithmeticError(("minimax reference LP", result.status, result.message))
        x, epsilon = result.x[:-1], result.x[-1]
        aggregate = self.cols @ x
        error = max(np.max(np.abs(self.rows @ x - residual), initial=0), np.max(-x, initial=0),
                    np.max(x - self.bounds[:, 1], initial=0),
                    np.max(np.abs(aggregate - target) - epsilon * self.online, initial=0))
        if error >= RESIDUAL_TOL:
            raise ArithmeticError(("minimax reference primal residual", float(error)))
        return float(epsilon)

    def rank_terms(self, residuals):
        """rank(J) = sum_i min(residual_i, c_i * |J intersect [1,T_i]|)."""
        residuals = np.atleast_2d(residuals)
        terms = np.zeros((len(residuals), self.horizon + 1, self.horizon + 1))
        for end, mask in self.end_groups:
            possible = self.caps[mask, None] * np.arange(end + 1)
            terms[:, end, :end + 1] = np.minimum(residuals[:, mask, None], possible).sum(axis=1)
        return terms

    def singleton_intervals(self, demands, p0, profiles, epsilon):
        """Exact projection formulas per coordinate, evaluated numerically in kW."""
        lower, upper = (a[:, None, :] for a in self.bands(profiles, epsilon))
        own = self.active[None]
        rest = self.online - own
        residual = demands.sum() - p0
        residual_lo = np.maximum(np.maximum(0, lower - rest).sum(axis=-1),
                                 residual - np.minimum(upper, rest).sum(axis=-1))
        residual_hi = np.minimum(np.minimum(upper, own).sum(axis=-1),
                                 residual - np.maximum(0, lower - own).sum(axis=-1))
        return np.maximum(0, demands - residual_hi), np.minimum(self.caps, demands - residual_lo)


def worst_subset(online, rank, energy, target, epsilon, slopes):
    """Find the worst LP-projection inequality by a count DP for each tail.

    Direction 0 selects a set J with lower-band sum exceeding rank(J).
    Direction 1 selects J's complement when the upper band on J is too small.
    """
    batch = len(target)
    width = len(online) + 1
    score = np.full((2, batch, width), -np.inf)
    score[:, :, 0] = 0
    penalty = epsilon[:, :, None] * online
    lower = target - penalty[0]
    neg_upper = -target - penalty[1]
    weight = np.zeros((2, batch, width)) if slopes else None
    for t, capacity in enumerate(online, 1):
        own_rank = rank[:, t, :t + 1]
        selected = score[:, :, :t].copy()
        unselected = score[:, :, :t + 1].copy()
        selected[0] += lower[:, t - 1, None]
        unselected[1] += neg_upper[:, t - 1, None]
        take = selected > unselected[:, :, 1:]
        score[:, :, 1:t + 1] = np.maximum(selected, unselected[:, :, 1:]) - own_rank[:, 1:]
        score[:, :, 0] = unselected[:, :, 0] - own_rank[:, 0]
        if slopes:
            chosen = weight[:, :, :t].copy()
            missed = weight[:, :, :t + 1].copy()
            chosen[0] += capacity
            missed[1] += capacity
            weight[:, :, 1:t + 1] = np.where(take, chosen, missed[:, :, 1:])
            weight[:, :, 0] = missed[:, :, 0]
    index = score.argmax(axis=2)
    violation = np.take_along_axis(score, index[:, :, None], axis=2)[:, :, 0]
    violation[1] += energy
    mass = np.take_along_axis(weight, index[:, :, None], axis=2)[:, :, 0] if slopes else None
    return violation, mass


def band_violation(online, rank, energy, target, epsilon):
    shape = (2, len(target))
    v, _ = worst_subset(online, rank, energy, target, np.full(shape, epsilon), False)
    return v.max(axis=0)


def minimax(online, rank, energy, target, *, iteration_counts=None):
    """Solve the LP value by optimizing the two families of time-subset ratios.

    At each iterate, the DP optimizes the signed deficit over all subsets. A
    positive deficit produces the exact next ratio for its subset. At termination
    the last attained ratio and absence of any larger ratio bracket the LP value
    to the reported floating-point residual. No bisection or tolerance grid.
    """
    if len(online) == 0:
        return np.zeros(len(target))
    values = np.zeros((2, len(target)))
    active = np.arange(len(target))
    output = np.zeros(len(target))
    for _ in range(2**len(online) + 1):
        v, mass = worst_subset(online, rank[active], energy[active], target[active], values, True)
        improving = (v > 1e-10) & (mass > 0)
        if iteration_counts is not None:
            iteration_counts[0, active] += 1
            iteration_counts[1:, active] += improving
        if np.any((v > RESIDUAL_TOL) & (mass <= 0)):
            raise ArithmeticError("infeasible residual energy even with unbounded aggregate band")
        stay = improving.any(axis=0)
        output[active[~stay]] = values[:, ~stay].max(axis=0)
        if not np.any(stay):
            return output
        values += np.divide(v, mass, where=improving, out=np.zeros_like(v))
        values = values[:, stay]
        active = active[stay]
    raise ArithmeticError("fractional optimization did not terminate")
