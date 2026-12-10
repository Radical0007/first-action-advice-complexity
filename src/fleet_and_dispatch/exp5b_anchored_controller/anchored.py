"""Current-state-only LLF-anchored four-class menus and advice selection."""
from itertools import permutations
from math import isfinite

import numpy as np

from common.control import _bucket_fills, baseline, box, fix_total, ordered_fill
from common.io import require


A4C = "A4C-Menu"
ALL_EDF = "A-All-EDF-Menu"
ALL_LDF = "A-All-LDF-Menu"
RANDOM = "A-Random-Menu"
MENU_METHODS = (A4C, ALL_EDF, ALL_LDF, RANDOM)
PURE_METHODS = ("4Class-Pure", "All-EDF-Pure", "All-LDF-Pure")
SHAPES = {A4C: (False, True), ALL_EDF: (False, False), ALL_LDF: (True, True),
          **dict(zip(PURE_METHODS, ((False, True), (False, False), (True, True))))}
TIE_TOL = 1e-4
PHYSICAL_TOL = 1e-11
THRESHOLD_RULE = (
    "K0 = max(2, min(6, floor(max_remaining_deadline/3))). "
    "For free virtual tasks with short side <= 3 and long side >= 4, cap K0 at the minimum long side minus 1; "
    "otherwise use K0."
)
ORDERS = np.array([(2, 0, 3, 1), (1, 0, 3, 2)] + list(permutations(range(4))))
TILTS = np.array([(1., 1.), (-1., -1.), (-1., 1.), (1., -1.), (.5, -.5),
                  (-.5, .5), (1., 0.), (-1., 0.), (0., 1.), (0., -1.)])


def split(caps, ends, demand):
    m = np.minimum(ends + 1, np.floor(demand / caps + 1e-12).astype(int))
    part = np.clip(demand - caps * m, 0., caps)
    v = np.r_[caps - part, part]
    m = np.r_[m, m + 1]
    stop = np.tile(ends, 2)
    h = stop + 1 - m
    fixed = np.where((h == 0) & (m > 0), v, 0.)
    free = (v > 0.) & (m > 0) & (h > 0)
    short, long = np.minimum(m, h), np.maximum(m, h)
    separated = free & (short <= 3) & (long >= 4)
    k0 = max(2, min(6, int(ends.max(initial=0)) // 3))
    k = int(np.min(long[separated] - 1, initial=k0))
    labels = np.where(m <= k, (h > k).astype(int), np.where(h <= k, 2, 3))
    return np.where(free, v, 0.), m, h, stop, fixed, labels, k


def first_bounds(caps, ends, demand, bounds=None):
    lo, hi = box(caps, ends, demand) if bounds is None else bounds
    require(np.max(lo - hi, initial=0) < PHYSICAL_TOL, "inconsistent physical box")
    return np.minimum(lo, hi), hi


def project_batch(actions, p, lo, hi):
    """Clip to the box and redistribute only the power lost during clipping."""
    x = np.clip(actions, lo, hi)
    delta = p - x.sum(axis=1)
    grow = delta >= 0
    margin = np.where(grow[:, None], hi - x, x - lo)
    mass = margin.sum(axis=1)
    fraction = np.clip(np.divide(delta, mass, where=mass > 0, out=np.zeros_like(delta)), -1., 1.)
    x += fraction[:, None] * margin
    residual = p - x.sum(axis=1)
    left = np.where(residual[:, None] >= 0, hi - x, x - lo)
    pivot = left.argmax(axis=1)
    row = np.arange(len(x))
    x[row, pivot] += np.copysign(np.minimum(np.abs(residual), left[row, pivot]), residual)
    return x


def distinct_rows(actions):
    _, first = np.unique(np.rint(actions * 1e10), axis=0, return_index=True)
    return actions[np.sort(first)]


def structured(caps, ends, demand, p, method, bounds):
    lo, hi = bounds
    if min(p - lo.sum(), hi.sum() - p) <= 1e-12:
        return np.array([fix_total(lo if p - lo.sum() <= 1e-12 else hi, p, lo, hi)])
    v, m, h, stop, fixed, labels, _ = split(caps, ends, demand)
    V = np.bincount(labels, weights=v, minlength=4)
    if V.sum() <= 1e-12:
        return np.array([fix_total(fixed[:len(caps)] + fixed[len(caps):], p, lo, hi)])
    P = float(np.clip(p - fixed.sum(), 0., V.sum()))
    caps_sorted = V[ORDERS]
    prefix = np.cumsum(caps_sorted, axis=1) - caps_sorted
    verts = np.empty_like(caps_sorted)
    np.put_along_axis(verts, ORDERS, np.clip(P - prefix, 0., caps_sorted), axis=1)
    verts = distinct_rows(verts)
    center = P * V / V.sum()
    endpoint = verts[np.argmax(np.sum((verts - verts[0])**2, axis=1))]
    t = np.linspace(0., 1., 17)[1:-1, None]
    line = verts[0] + t * (endpoint - verts[0])
    mid = .5 * verts + .5 * center
    macro = np.vstack((verts, center, line, mid, np.tile(center, (len(TILTS), 1))))
    tilts = np.vstack((np.zeros((len(macro) - len(TILTS), 2)), TILTS))
    if len(verts) == 1 and (V[1] > 0. or V[2] > 0.):
        u = np.linspace(-1., 1., 33)
        macro = np.vstack((macro, np.tile(center, (len(u), 1))))
        tilts = np.vstack((tilts, np.column_stack((u, -u))))
    virtual = np.broadcast_to(fixed, (len(macro), len(v))).copy()
    for group in (0, 3):
        ix = np.flatnonzero((labels == group) & (v > 0.))
        if ix.size:
            virtual[:, ix] = macro[:, group, None] * (v[ix] / V[group])
    for group, keys, reverse in zip((1, 2), (m, h), SHAPES[method], strict=True):
        ix = np.flatnonzero((labels == group) & (v > 0.))
        for order, values in _bucket_fills(v, stop, keys, ix, macro[:, group], tilts[:, group - 1], reverse):
            virtual[:, order] = values
    return project_batch(virtual[:, :len(caps)] + virtual[:, len(caps):], p, lo, hi)


def random_actions(lo, hi, p, count, rng):
    width = hi - lo
    budget = p - lo.sum()
    fraction = np.clip(budget / max(width.sum(), 1e-15), 0., 1.)
    center = lo + width * fraction
    points = np.empty((count, len(lo)))
    for k in range(count):
        greedy = lo + ordered_fill(width, budget, rng.permutation(len(lo)))
        mixing = rng.uniform(.4, 1.)
        points[k] = mixing * greedy + (1. - mixing) * center
    return project_batch(points, p, lo, hi)


def farthest(points, seeds, count, caps):
    """Normalize each public coordinate by its nameplate rate for sampling."""
    selection = list(seeds)
    available = np.ones(len(points), dtype=bool)
    if selection:
        available[:len(selection)] = False
    distance = np.full(len(points), np.inf)
    for seed in selection:
        distance = np.minimum(distance, (((points - seed) / caps)**2).sum(axis=1))
    while len(selection) < min(count, len(points)):
        i = int(np.argmax(np.where(available, distance, -1.)))
        point = points[i]
        selection.append(point)
        available[i] = False
        distance = np.minimum(distance, (((points - point) / caps)**2).sum(axis=1))
    return np.stack(selection)


def build_anchored_menu(method, caps, ends, demand, p, bits, rng=None, bounds=None):
    """Decode only public state; row 0 is exactly the common LLF baseline."""
    if method not in MENU_METHODS or not isinstance(bits, (int, np.integer)) or bits < 1:
        raise ValueError((method, bits))
    lo, hi = first_bounds(caps, ends, demand, bounds)
    require(lo.sum() - PHYSICAL_TOL <= p <= hi.sum() + PHYSICAL_TOL, "first total outside physical box")
    anchor = baseline("LLF", caps, ends, demand, p, (lo, hi))
    if min(p - lo.sum(), hi.sum() - p) <= 1e-12:
        return anchor[None]
    count = 2**bits
    if method == RANDOM:
        if rng is None:
            rng = np.random.default_rng(20261209)
        pool = random_actions(lo, hi, p, 3 * count, rng)
        return distinct_rows(np.vstack((anchor, pool)))[:count]
    pool = structured(caps, ends, demand, p, method, (lo, hi))
    points = distinct_rows(np.vstack((anchor, pool)))
    return farthest(points, points[:1], count, caps)


def build_pure_menu(method, caps, ends, demand, p, bits):
    bounds = first_bounds(caps, ends, demand)
    pool = distinct_rows(structured(caps, ends, demand, p, method, bounds))
    return farthest(pool, pool[:2], 2**bits, caps)


def select_anchored_code(candidates, scores, anchor_action, tie_tol=TIE_TOL):
    """Return (index, intervened). Normalize by the public anchor's Euclidean norm."""
    scores = np.asarray(scores)
    require(len(scores) == len(candidates) > 0 and isfinite(float(scores.min())), "invalid advice scores")
    best = float(scores.min())
    if scores[0] <= best + tie_tol:
        return 0, False
    options = np.flatnonzero(scores <= best + tie_tol)
    scale = max(float(np.linalg.norm(anchor_action)), 1e-12)
    offsets = (candidates[options] - anchor_action) / scale
    choice = int(options[np.argmin(np.einsum("ij,ij->i", offsets, offsets))])
    return choice, True
