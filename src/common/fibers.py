"""Small subset-cut LPs, with integer primal or Farkas witnesses."""
from fractions import Fraction
from itertools import combinations
from math import lcm
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from .io import require
from .packing import greedy_packing
from .transport import solve


class FiberLP:
    """Eliminate the exact first-total equation to use n-1 variables."""

    def __init__(self, fleet, futures):
        self.n = len(fleet.caps)
        full = (1 << self.n) - 1
        members = ((np.arange(full + 1)[:, None] >> np.arange(self.n)) & 1)
        online = np.array(fleet.online[1:], dtype=np.int64)
        caps = np.array(fleet.caps, dtype=np.int64)
        per_row = caps[:, None] * (np.array(fleet.ends)[:, None] >= np.arange(1, len(online) + 1))
        subset = members @ per_row
        future = np.asarray(futures, dtype=np.int64)
        low = np.maximum(0, future[:, None, :, 0] - (online - subset)).sum(axis=-1)
        high = np.minimum(future[:, None, :, 1], subset).sum(axis=-1)
        residual = sum(fleet.demands) - fleet.p0
        require(np.all((low[:, full] <= residual) & (residual <= high[:, full])), "infeasible tail total")
        d = members @ np.array(fleet.demands)
        complements = full ^ np.arange(full + 1)
        first_upper = np.minimum(np.minimum(np.minimum(members @ caps, fleet.p0), d - low),
                                 fleet.p0 - d[complements] + high[:, complements])
        split = (1 << (self.n - 1))
        masks = np.arange(1, split)
        self.lo = fleet.p0 - first_upper[:, full ^ masks]
        self.hi = first_upper[:, masks]
        self.first_upper = first_upper
        self.normals = members[masks, :-1]
        self.constraint = np.vstack((self.normals, -self.normals))
        self.farkas_eq = np.vstack((self.constraint.T, np.ones(len(self.constraint), dtype=np.int64)))
        self.farkas_rhs = np.r_[np.zeros(self.n - 1), 1.]
        self.p0 = fleet.p0
        self.goal = np.arange(1., self.n)**2

    def test(self, lo, hi, guesses=()):
        """Return feasibility and its independently checkable rational witness."""
        reversed_box = np.flatnonzero(lo > hi)
        if len(reversed_box):
            return {"kind": "interval", "normal": int(reversed_box[0])}
        for point in guesses:
            q = self.normals @ point
            if np.all((lo <= q) & (q <= hi)):
                return {"kind": "point", "q": point.tolist(), "den": 1}
        rhs = np.r_[hi, -lo]
        result = solve(self.goal, A_ub=self.constraint, b_ub=rhs, bounds=[(None, None)] * (self.n - 1))
        if result.success:
            for den in range(1, 4):
                q = np.rint(result.x * den).astype(np.int64)
                image = self.constraint @ q
                if np.all(image <= rhs * den):
                    return {"kind": "point", "q": q.tolist(), "den": den}
            raise ArithmeticError(("LP primal could not be reconstructed", result.x))
        require(result.status == 2, ("subset LP status", result.status, result.message))
        dual = solve(rhs.astype(float), A_eq=self.farkas_eq, b_eq=self.farkas_rhs,
                     bounds=(0, None))
        require(dual.success, ("Farkas LP", dual.status))
        rationals = [Fraction(float(value)).limit_denominator(10_000) for value in dual.x]
        scale = lcm(*(x.denominator for x in rationals))
        weights = np.array([int(x * scale) for x in rationals], dtype=np.int64)
        require(np.all(weights >= 0) and np.all(weights @ self.constraint == 0)
                and int(weights @ rhs) < 0, ("invalid exact Farkas witness", result.message))
        return {"kind": "farkas", "weights": [[int(i), int(weights[i])] for i in np.flatnonzero(weights)]}

    def hit_masks(self, point_numerators, den):
        q = point_numerators @ self.normals.T
        count = len(self.lo)
        for chunk_start in range(0, len(q), 256):
            batch = q[chunk_start:chunk_start + 256]
            hit = ((batch[:, None, :] >= self.lo * den) &
                   (batch[:, None, :] <= self.hi * den)).all(axis=-1)
            if count <= 63:
                values = hit @ (np.uint64(1) << np.arange(count, dtype=np.uint64))
                yield from map(int, values)
            else:
                yield from (int.from_bytes(row.tobytes(), "little")
                            for row in np.packbits(hit, axis=1, bitorder="little"))


def color_upper(incompatibility):
    """DSATUR partition into pairwise compatible sets (an upper bound on packing)."""
    n = len(incompatibility)
    neighbors = [set(np.flatnonzero(row)) for row in incompatibility]
    used = [set() for _ in neighbors]
    todo = set(range(n))
    colors = []
    while todo:
        i = max(todo, key=lambda j: (len(used[j]), len(neighbors[j]), -j))
        color = next((j for j in range(len(colors)) if j not in used[i]), len(colors))
        if color == len(colors):
            colors.append([])
        colors[color].append(i)
        todo.remove(i)
        for j in neighbors[i] & todo:
            used[j].add(color)
    return colors


def maximum_packing(incompatibility, limit):
    n = len(incompatibility)
    initial = greedy_packing(incompatibility)
    coloring = color_upper(incompatibility)
    compatibility = [(i, j) for i, j in combinations(range(n), 2) if not incompatibility[i, j]]
    rows = compatibility + [tuple(group) for group in coloring]
    indices = [(index, i) for index, row in enumerate(rows) for i in row]
    k, v = np.asarray(indices).T
    matrix = csr_matrix((np.ones(len(k)), (k, v)), shape=(len(rows), n))
    constraints = LinearConstraint(matrix, -np.inf, np.ones(len(rows)))
    result = milp(-np.ones(n), integrality=np.ones(n), bounds=Bounds(0, 1), constraints=constraints,
                  options={"time_limit": limit, "mip_rel_gap": 0.0})
    if result.x is not None:
        proposed = list(map(int, np.flatnonzero(result.x > 0.5)))
        require(all(incompatibility[i, j] for i, j in combinations(proposed, 2)), "invalid MILP packing")
        if len(proposed) > len(initial):
            initial = proposed
    bound = len(coloring)
    dual = getattr(result, "mip_dual_bound", None)
    if dual is not None and np.isfinite(dual):
        bound = min(bound, int(np.floor(-dual + 1e-6)))
    require(len(initial) <= bound, "inconsistent packing bounds")
    proof = {"members": initial, "upper": bound, "exact": len(initial) == bound,
             "milp_status": int(result.status), "color_groups": coloring, "milp_dual": dual}
    return proof


def greedy_cover(masks, population):
    pending = (1 << population) - 1
    result = []
    while pending:
        best = max(masks, key=lambda m: ((m & pending).bit_count(), m))
        require(best & pending, "incomplete set cover")
        result.append(best)
        pending &= ~best
    return result


def prune(masks):
    retained = []
    for mask in sorted(masks, key=lambda m: (-m.bit_count(), -m)):
        if not any(mask & larger == mask for larger in retained):
            retained.append(mask)
    return retained


def milp_cover(masks, population, limit):
    retained = prune(masks)
    initial = greedy_cover(retained, population)
    if len(initial) == 1 or limit <= .03:
        return initial, len(initial) == 1, 1
    ij = np.array([(i, j) for j, mask in enumerate(retained) for i in range(population) if mask >> i & 1])
    mat = csr_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(population, len(retained)))
    result = milp(np.ones(len(retained)), integrality=np.ones(len(retained)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(mat, 1, np.inf),
                  options={"time_limit": limit, "mip_rel_gap": 0.0})
    if result.x is not None:
        proposal = [retained[j] for j in np.flatnonzero(result.x > 0.5)]
        if len(proposal) < len(initial):
            initial = proposal
    union = 0
    for menu in initial:
        union |= menu
    require(union == (1 << population) - 1, "invalid cover")
    dual = getattr(result, "mip_dual_bound", None)
    bound = int(np.ceil(dual - 1e-6)) if dual is not None and np.isfinite(dual) else 1
    return initial, result.status == 0, bound


def enumerate_e4_vertices(fiber, candidates, deadline):
    """Complete E4 candidate cover from the arrangement's exact rational vertices."""
    levels = [np.unique(np.r_[lo, hi]) for lo, hi in zip(fiber.lo.T, fiber.hi.T)]
    for group in combinations(range(len(fiber.normals)), 3):
        if perf_counter() >= deadline:
            return False
        matrix = fiber.normals[list(group)]
        det = int(round(np.linalg.det(matrix)))
        if not det:
            continue
        adj = np.rint(abs(det) * np.linalg.inv(matrix)).astype(np.int64)
        require(np.array_equal(adj @ matrix, abs(det) * np.eye(3, dtype=np.int64)), "integer adjugate")
        triples = np.stack(np.meshgrid(*(levels[j] for j in group), indexing="ij"), axis=-1).reshape(-1, 3)
        den = abs(det)
        for start in range(0, len(triples), 2048):
            if perf_counter() >= deadline:
                return False
            points = triples[start:start + 2048] @ adj.T
            for q, mask in zip(points, fiber.hit_masks(points, den)):
                if mask and mask not in candidates:
                    candidates[mask] = (tuple(map(int, q)), den)
    return True
