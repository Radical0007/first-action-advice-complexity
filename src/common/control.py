"""Causal dispatch, public four-class menus, and experiment protocols."""
from itertools import permutations
from time import perf_counter

import numpy as np

from .io import require
from .transport import RESIDUAL_TOL, Transport, minimax


BASELINES = ("EDF", "LDF", "LLF", "Prop-Rate", "Prop-Urgency")
MENU_TYPES = ("4Class-Menu", "All-EDF-Menu", "Random-Feasible-Menu")
SINGLE_METHODS = ([(m, 0) for m in BASELINES] + [(m, b) for m in MENU_TYPES for b in range(1, 5)]
                  + [("Offline-Oracle", None)])
ROLL_METHODS = [(m, 0) for m in BASELINES] + [("4Class-Menu", b) for b in range(1, 4)]
MACRO_ORDERS = np.array([(2, 0, 3, 1), (1, 0, 3, 2)] + list(permutations(range(4))))
EPS_PHYSICAL = RESIDUAL_TOL


def box(caps, ends, demands):
    return np.maximum(0., demands - caps * ends), np.minimum(caps, demands)


def ordered_fill(caps, budget, order):
    ordered = caps[order]
    prefix = np.cumsum(ordered) - ordered
    result = np.empty_like(caps)
    result[order] = np.clip(budget - prefix, 0, ordered)
    return result


def fix_total(action, total, lo, hi):
    action = np.clip(action, lo, hi)
    difference = total - action.sum()
    margin = hi - action if difference >= 0. else action - lo
    if abs(difference) > 3e-15 and len(action):
        j = int(margin.argmax())
        action[j] += np.copysign(min(abs(difference), margin[j]), difference)
    return action


def waterfill(lo, hi, weights, total):
    if total <= lo.sum() + 1e-13:
        return lo.copy()
    if total >= hi.sum() - 1e-13:
        return hi.copy()
    weights = np.maximum(weights, 1e-15)
    knots = np.r_[lo / weights, hi / weights]
    slopes = np.r_[weights, -weights]
    order = knots.argsort(kind="stable")
    knots = knots[order]
    derivative = np.cumsum(slopes[order])
    values = np.r_[lo.sum(), lo.sum() + np.cumsum(np.diff(knots) * derivative[:-1])]
    i = min(len(knots) - 2, max(0, int(np.searchsorted(values, total, side="right")) - 1))
    level = knots[i] + (total - values[i]) / max(derivative[i], 1e-15)
    return fix_total(weights * level, total, lo, hi)


def baseline(method, caps, ends, demand, p, bounds=None):
    lo, hi = box(caps, ends, demand) if bounds is None else bounds
    if method == "Prop-Rate":
        return waterfill(lo, hi, caps, p)
    if method == "Prop-Urgency":
        return waterfill(lo, hi, demand / (ends + 1), p)
    key = ends if method == "EDF" else -ends if method == "LDF" else (ends + 1) * caps - demand
    grow = ordered_fill(hi - lo, p - lo.sum(), np.argsort(key, kind="stable"))
    return fix_total(lo + grow, p, lo, hi)


def split(caps, ends, demand):
    m = np.minimum(ends + 1, np.floor(demand / caps + 1e-12).astype(int))
    remainder = np.clip(demand - m * caps, 0., caps)
    v = np.r_[caps - remainder, remainder]
    m = np.r_[m, m + 1]
    ends = np.tile(ends, 2)
    h = ends + 1 - m
    fixed = np.where((h == 0) & (m > 0), v, 0.)
    free = (m > 0) & (h > 0)
    threshold = max(2, min(4, int(ends.max(initial=0)) // 4))
    # 0=S, 1=L, 2=H, 3=M.
    label = np.where(m <= threshold, (h > threshold).astype(int),
                     np.where(h <= threshold, 2, 3))
    return np.where(free, v, 0.), m, h, ends, fixed, free, label


def _bucket_fills(v, ends, keys, indices, total, tilt, reverse):
    bunches = [indices[keys[indices] == k] for k in np.unique(keys[indices])]
    sizes = np.array([v[g].sum() for g in bunches])
    if len(sizes) == 0:
        return []
    proportional = total[:, None] * (sizes / sizes.sum())
    before = np.cumsum(sizes) - sizes
    after = sizes.sum() - np.cumsum(sizes)
    forward = np.clip(total[:, None] - before, 0, sizes)
    backward = np.clip(total[:, None] - after, 0, sizes)
    target = proportional + np.abs(tilt[:, None]) * (
        np.where(tilt[:, None] >= 0, forward, backward) - proportional)
    plans = []
    for j, group in enumerate(bunches):
        order = group[np.argsort(-ends[group] if reverse else ends[group], kind="stable")]
        slots = v[order]
        before = np.cumsum(slots) - slots
        plans.append((order, np.clip(target[:, j, None] - before, 0, slots)))
    return plans


def _distinct_order(vectors, features, count):
    _, first = np.unique(np.rint(vectors * 1e10), axis=0, return_index=True)
    indices = np.sort(first)
    if len(indices) <= 2:
        return vectors[indices]
    count = min(count, len(indices))
    chosen = [int(i) for i in indices[:2] if i <= 1]
    if not chosen:
        chosen = [int(indices[0])]
    work = features[indices]
    distance = np.full(len(indices), np.inf)
    for i in chosen:
        distance = np.minimum(distance, np.sum((work - features[i])**2, axis=1))
    while len(chosen) < count:
        j = int(np.argmax(distance))
        i = int(indices[j])
        if i in chosen:
            i = next(int(x) for x in indices if x not in chosen)
        chosen.append(i)
        distance = np.minimum(distance, np.sum((work - features[i])**2, axis=1))
        distance[np.isin(indices, chosen)] = -1.
    return vectors[chosen]


def fourclass(caps, ends, demand, p, max_bits, reverse=True):
    n = len(caps)
    lo, hi = box(caps, ends, demand)
    if p - lo.sum() <= 1e-12 or hi.sum() - p <= 1e-12:
        return np.array([fix_total(lo if p - lo.sum() <= 1e-12 else hi, p, lo, hi)])
    v, m, h, remaining, fixed, free, label = split(caps, ends, demand)
    V = np.bincount(label, weights=v, minlength=4)
    P = float(np.clip(p - fixed.sum(), 0., V.sum()))
    ordered = V[MACRO_ORDERS]
    prefix = np.cumsum(ordered, axis=1) - ordered
    macro = np.empty_like(ordered)
    np.put_along_axis(macro, MACRO_ORDERS, np.clip(P - prefix, 0, ordered), axis=1)
    unique, first = np.unique(np.rint(macro * 1e10), axis=0, return_index=True)
    # Retain both analytic branches in their original order, even when they coincide.
    verts = macro[np.r_[0, 1, np.sort(first[first >= 2])]]
    center = P * V / V.sum()
    capacity = 2**max_bits
    if capacity == 2 and np.max(np.abs(verts[0] - verts[1])) > 1e-10:
        terms = verts[:2]
        tilts = np.zeros((2, 2))
    else:
        endpoint = verts[int(np.argmax(np.sum((verts - verts[0])**2, axis=1)))]
        fraction = np.linspace(0., 1., 17)[1:-1, None]
        between = verts[0] + fraction * (endpoint - verts[0])
        tilt = np.array([(1., 1.), (-1., -1.), (-1., 1.), (1., -1.),
                         (.5, -.5), (-.5, .5), (1., 0.), (0., -1.)])
        # Low-dimensional experiment points only. Bucket tilts never alter their EDF/LDF order.
        terms = np.vstack((verts, center, between, np.tile(center, (len(tilt), 1))))
        tilts = np.vstack((np.zeros((len(terms) - len(tilt), 2)), tilt))
        if len(unique) == 1 and (V[1] > 0. or V[2] > 0.):
            grid = np.linspace(-1, 1, 33)
            terms = np.vstack((terms, np.tile(center, (len(grid), 1))))
            tilts = np.vstack((tilts, np.column_stack((grid, -grid))))
    virtual = np.broadcast_to(fixed, (len(terms), len(v))).copy()
    for group in (0, 3):
        idx = np.flatnonzero(free & (v > 0) & (label == group))
        if len(idx):
            virtual[:, idx] = terms[:, group, None] * v[idx] / V[group]
    for group, keys, order in ((1, m, False), (2, h, reverse)):
        idx = np.flatnonzero(free & (v > 0) & (label == group))
        for indices, allocation in _bucket_fills(v, remaining, keys, idx, terms[:, group],
                                                  tilts[:, group - 1], order):
            virtual[:, indices] = allocation
    actions = virtual[:, :n] + virtual[:, n:]
    normalized = np.divide(terms, V, out=np.zeros_like(terms), where=V > 0)
    # Features are public group totals and subgroup tilts. They do not depend on the H ordering.
    features = np.column_stack((normalized, tilts / 4))
    chosen = _distinct_order(actions, features, capacity)
    return np.stack([fix_total(a, p, lo, hi) for a in chosen])


def random_menu(caps, ends, demand, p, bits, rng):
    lo, hi = box(caps, ends, demand)
    if min(p - lo.sum(), hi.sum() - p) <= 1e-12:
        return np.array([fix_total(baseline("Prop-Rate", caps, ends, demand, p), p, lo, hi)])
    count = 2**bits
    candidates = []
    known = set()
    center = waterfill(lo, hi, caps, p)
    for _ in range(count * 3):
        order = rng.permutation(len(caps))
        endpoint = lo + ordered_fill(hi - lo, p - lo.sum(), order)
        z = rng.uniform(.65, 1.)
        action = fix_total(z * endpoint + (1. - z) * center, p, lo, hi)
        key = tuple(np.rint(action * 1e10))
        if key not in known:
            candidates.append(action)
            known.add(key)
            if len(candidates) == count:
                break
    return np.stack(candidates)


def build_menu(method, caps, ends, demand, p, bits, rng):
    if method == "Random-Feasible-Menu":
        return random_menu(caps, ends, demand, p, bits, rng)
    return fourclass(caps, ends, demand, p, bits, reverse=method == "4Class-Menu")


def action_error(action, total, lo, hi):
    return float(max(np.max(np.abs(action.sum(axis=-1) - total), initial=0.),
                     np.max(lo - action, initial=0.), np.max(action - hi, initial=0.)))


def values(transport, residuals, targets):
    rank = transport.rank_terms(residuals)
    return minimax(transport.online, rank, residuals.sum(axis=1), targets)


def cross_values(transport, residuals, targets):
    count = len(targets)
    output = []
    for start in range(0, len(residuals), 8):
        chunk = residuals[start:start + 8]
        rank = transport.rank_terms(chunk)
        result = minimax(transport.online, np.repeat(rank, count, axis=0),
                         np.repeat(chunk.sum(axis=1), count), np.tile(targets, (len(chunk), 1)))
        output.append(result.reshape(len(chunk), count))
    return np.vstack(output)


def single_step(caps, ends, demand, targets, rng):
    """Build one public table per state and score every action-profile combination."""
    p0 = float(targets[0, 0])
    require(np.all(np.abs(targets[:, 0] - p0) < EPS_PHYSICAL), "public first total drift")
    transport = Transport(caps, ends, targets.shape[1] - 1)
    lo, hi = box(caps, ends, demand)
    profiles = targets[:, 1:]
    rows = {}
    code_indices = {}
    action_sets = {}
    method_resources = {}
    crosschecks = []
    residual_max = 0.
    for method in BASELINES + MENU_TYPES:
        if method in BASELINES:
            time_before = perf_counter()
            actions = np.array([baseline(method, caps, ends, demand, p0)])
            builds = {0: (len(actions), 1000 * (perf_counter() - time_before))}
        else:
            builds = {}
            method_seed = int(rng.integers(2**32))
            for bits in range(1, 5):
                time_before = perf_counter()
                action = build_menu(method, caps, ends, demand, p0, bits, np.random.default_rng(method_seed))
                builds[bits] = (len(action), 1000 * (perf_counter() - time_before), action)
            # Each independently constructed public codebook is evaluated on the same curves.
            actions, inv = np.unique(np.vstack([item[2] for item in builds.values()]), axis=0, return_inverse=True)
        violation = action_error(actions, p0, lo, hi)
        require(violation < EPS_PHYSICAL, ("single-step action physics", method, violation))
        residual_max = max(residual_max, violation)
        residual = np.maximum(0., demand - actions)
        score = cross_values(transport, residual, profiles)
        for code in (0, len(actions) - 1):
            index = int(rng.integers(len(targets)))
            primal = transport.direct_minimax(residual[code], profiles[index])
            gap = abs(float(score[code, index]) - primal)
            require(gap < 1e-9, ("projected minimax vs HiGHS", method, gap))
            crosschecks.append(gap)
        cursor = 0
        for bits, entry in builds.items():
            menu_count, build_ms = entry[:2]
            use = np.array([0]) if method in BASELINES else inv[cursor:cursor + menu_count]
            cursor += menu_count
            menu_score = score[use]
            indices = menu_score.argmin(axis=0)
            key = (method, bits)
            rows[key] = menu_score[indices, np.arange(len(indices))]
            code_indices[key] = indices
            action_sets[key] = actions[use]
            method_resources[key] = {"build_ms": build_ms, "menu_size": menu_count}
    method2 = ("Offline-Oracle", None)
    rows[method2] = np.zeros(len(profiles))
    code_indices[method2] = np.full(len(profiles), -1)
    method_resources[method2] = {"build_ms": None, "menu_size": None}
    return rows, code_indices, action_sets, method_resources, {
        "direct_lp_checks": len(crosschecks), "max_direct_lp_difference": max(crosschecks),
        "max_first_action_residual": residual_max,
    }


def rollout_static(caps, ends, demands, targets, methods=ROLL_METHODS, seed=20261209):
    """Numerical rollout on nested prefixes. All slots including forced terminal delivery are checked."""
    horizon = targets.shape[1] - 1
    count, n = len(targets), len(caps)
    rest = np.broadcast_to(demands, (len(methods), count, n)).copy()
    relative = np.zeros((len(methods), count, horizon + 1))
    plans = np.zeros((len(methods), count, horizon + 1, n))
    elapsed = np.zeros(len(methods))
    codebook_total = np.zeros(len(methods), dtype=np.int64)
    codebook_slots = np.zeros(len(methods), dtype=np.int64)
    worst_residual = 0.
    active_slots = 0
    rng = np.random.default_rng(seed)
    for t in range(horizon + 1):
        live = ends >= t
        current = caps[live]
        if not len(current):
            continue
        active_slots += 1
        remaining = ends[live] - t
        future = Transport(current, remaining, horizon - t)
        for k, (method, bits) in enumerate(methods):
            started = perf_counter()
            demand = rest[k][:, live]
            lo, hi = box(current, remaining, demand)
            p = np.clip(targets[:, t], lo.sum(axis=1), hi.sum(axis=1))
            if bits == 0:
                actions = np.stack([baseline(method, current, remaining, d, q, (a, b))
                                    for d, q, a, b in zip(demand, p, lo, hi)])
            else:
                menus = [build_menu(method, current, remaining, d, q, bits, rng) for d, q in zip(demand, p)]
                lengths = np.array([len(menu) for menu in menus])
                codebook_total[k] += lengths.sum()
                codebook_slots[k] += count
                joined = np.vstack(menus)
                owner = np.repeat(np.arange(count), lengths)
                residual = np.maximum(0., demand[owner] - joined)
                score = values(future, residual, targets[owner, t + 1:]) if t < horizon else np.zeros(len(owner))
                cuts = np.r_[0, np.cumsum(lengths)]
                indices = [cuts[i] + np.argmin(score[cuts[i]:cuts[i + 1]]) for i in range(count)]
                actions = joined[indices]
            elapsed[k] += perf_counter() - started
            error = action_error(actions, p, lo, hi)
            require(error < EPS_PHYSICAL, ("rollout action physics", method, bits, t, error))
            worst_residual = max(worst_residual, error)
            relative[k, :, t] = np.abs(actions.sum(axis=1) - targets[:, t]) / current.sum()
            rest[k][:, live] = np.maximum(0., demand - actions)
            plans[k, :, t][:, live] = actions
            require(np.max(np.abs(rest[k][:, ends == t]), initial=0.) < EPS_PHYSICAL,
                    ("rollout departure energy", method, bits, t))
    residual = np.max(np.abs(plans.sum(axis=2) - demands), initial=0.)
    require(residual < EPS_PHYSICAL, ("rollout total energy check", float(residual)))
    peaks = relative.max(axis=-1)
    rmses = np.sqrt((relative**2).sum(axis=-1) / active_slots)
    return peaks, rmses, elapsed, relative, plans, {
        "active_slots": active_slots, "max_action_residual": worst_residual,
        "max_delivery_residual": float(residual), "full_delivery_trajectories": len(methods) * count,
        "total_method_slot_calls": len(methods) * count * active_slots,
        "effective_menu_mean": np.divide(codebook_total, codebook_slots,
                                        out=np.ones(len(methods)), where=codebook_slots > 0).tolist(),
    }
