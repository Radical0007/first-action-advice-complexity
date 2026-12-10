"""Paired, deterministic EV fleets and optimal boundary profiles."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse

from .io import require
from .transport import solve


MASTER_SEED = 20261209
UNIT = 10000
HORIZON = 24
BENCHMARK_ID = {"A": 0, "B": 1}


def random_stream(benchmark, n, replicate, channel):
    return np.random.default_rng(np.random.SeedSequence(
        [MASTER_SEED, BENCHMARK_ID[benchmark], n, replicate, channel]))


@dataclass
class Depot:
    caps: np.ndarray
    ends: np.ndarray
    demands: np.ndarray
    p0: int

    @property
    def online(self):
        return self.caps @ (self.ends[:, None] >= np.arange(HORIZON + 1))

    def compact(self):
        return {"c_units": self.caps.tolist(), "ends": self.ends.tolist(),
                "d_units": self.demands.tolist(), "p0_units": self.p0}


def make_depot(benchmark, n, replicate, ratio=None, urgency=None):
    rng = random_stream(benchmark, n, replicate, 0)
    if benchmark == "A":
        power = rng.choice([3.7, 7.2, 11.0, 22.0], size=n, p=[0.25, 0.35, 0.25, 0.15])
        early = rng.random(n) < 0.4
        ends = np.where(early, rng.integers(3, 11, n), rng.integers(11, 25, n))
        groups = np.searchsorted([0.25, 0.75], rng.random(n))
        low = np.array([0.12, 0.35, 0.70])[groups]
        high = np.array([0.35, 0.70, 0.92])[groups]
        quantile = rng.random(n)
        utilization = low + quantile * (high - low)
        if urgency == "relaxed":
            utilization = 0.12 + 0.23 * quantile
        elif urgency == "tight":
            utilization = 0.70 + 0.22 * quantile
        slots = utilization * (ends + 1)
    else:
        power = None
        group = rng.permutation(np.arange(n) % 4)
        ends = np.where(group == 0, rng.integers(4, 7, n), rng.integers(15, 25, n))
        flank = rng.uniform(1.10, 2.90, n)
        short = (ends + 1) / 2 + rng.uniform(-0.23, 0.23, n)
        middle = (ends + 1) * rng.uniform(0.38, 0.62, n)
        slots = np.select([group == 0, group == 1, group == 2],
                          [short, flank, ends + 1 - flank], default=middle)
        ratio = 20 if ratio is None else ratio
    if ratio is not None:
        percentiles = np.r_[0.0, rng.random(n - 2), 1.0]
        rng.shuffle(percentiles)
        # Integer endpoints guarantee the intended ratio exactly.
        power = 3.7 * np.power(ratio, percentiles)
    caps = np.rint(power * UNIT).astype(np.int64)
    demands = np.rint(slots * caps).astype(np.int64)
    lower = np.maximum(0, demands - ends * caps).sum()
    upper = np.minimum(caps, demands).sum()
    p0 = int(round(lower + (upper - lower) * rng.uniform(0.35, 0.65)))
    return Depot(caps, ends, demands, p0)


WEIGHT_FAMILIES = ("Gaussian", "Early-heavy", "Late-heavy", "Duck", "AGC", "Pulse")


def weights(rng, T, family, retry):
    hours = np.linspace(0, 1, T)
    noise = rng.normal(size=T)
    if family == "Gaussian":
        return noise
    # The jitter randomizes ranks across draws while retaining the named stress shape.
    jitter = (0.23 + 0.065 * min(retry, 16)) * noise
    if family == "Early-heavy":
        return -hours + jitter
    if family == "Late-heavy":
        return hours + jitter
    if family == "Duck":
        return -0.82 * np.exp(-((hours - 0.5) / 0.22)**2) + 0.9 * hours**3 + jitter
    if family == "AGC":
        return 0.7 * (-1.0)**(np.arange(T) + rng.integers(2)) + jitter
    start = rng.integers(T)
    span = rng.integers(1, max(2, T // 4))
    return 1.2 * ((np.arange(T) - start) % T < span) + jitter


class BoundaryLP:
    """Specialized continuous LP solver for max w·p at fixed first total.

    Once the first row entry is fixed, each row charges its remaining energy in
    decreasing future-slot weight. Over its first-slot interval the value is
    concave piecewise linear, with at most two marginal segments. Assigning the
    remaining first-slot total in decreasing marginal value optimizes the LP.
    """

    def __init__(self, depot):
        self.depot = depot
        self.lo = np.maximum(0, depot.demands - depot.ends * depot.caps)
        self.hi = np.minimum(depot.caps, depot.demands)
        self.times = np.arange(HORIZON + 1)
        self.cars, self.slots = np.nonzero(depot.ends[:, None] >= self.times)
        edge = np.arange(len(self.cars))
        self.eq = sparse.csr_matrix(
            (np.r_[np.ones(len(edge)), np.ones(np.sum(self.slots == 0))],
             (np.r_[self.cars, np.full(np.sum(self.slots == 0), len(depot.caps))],
              np.r_[edge, edge[self.slots == 0]])),
            shape=(len(depot.caps) + 1, len(edge)))
        self.bounds = np.column_stack((np.zeros(len(edge)), depot.caps[self.cars] / UNIT))

    def optimum(self, objective):
        fleet = self.depot
        n = len(fleet.caps)
        order = np.argsort(-objective, kind="stable")
        orders = [order[order < end] for end in fleet.ends]
        remaining_at_lo = fleet.demands - self.lo
        full, fraction = np.divmod(remaining_at_lo, fleet.caps)
        segments = []
        for i, width in enumerate(self.hi - self.lo):
            if width == 0:
                continue
            if fraction[i]:
                first = min(int(width), int(fraction[i]))
                segments.append((objective[orders[i][full[i]]], i, first))
                width -= first
            if width:
                segments.append((objective[orders[i][full[i] - 1]], i, int(width)))
        first = self.lo.copy()
        room = int(fleet.p0 - first.sum())
        for _, i, width in sorted(segments):
            if room == 0:
                break
            placed = min(room, width)
            room -= placed
            first[i] += placed
        require(room == 0, "first total outside boundary LP")
        plans = np.zeros((n, len(self.times)), dtype=np.int64)
        plans[:, 0] = first
        for i, slots in enumerate(orders):
            c = fleet.caps[i]
            q, r = divmod(int(fleet.demands[i] - first[i]), int(c))
            plans[i, 1 + slots[:q]] = c
            if r:
                plans[i, 1 + slots[q]] = r
        require(np.array_equal(plans.sum(axis=1), fleet.demands), "boundary primal row residual")
        require(np.all((plans >= 0) & (plans <= fleet.caps[:, None]))
                and not np.any(plans[self.times > fleet.ends[:, None]])
                and int(first.sum()) == fleet.p0, "boundary primal physical bounds")
        return plans.sum(axis=0), first

    def check_objective(self, objective, profile):
        result = solve(-np.r_[0., objective][self.slots], bounds=self.bounds,
                       A_eq=self.eq, b_eq=np.r_[self.depot.demands, self.depot.p0] / UNIT)
        require(result.success, ("boundary reference LP", result.message))
        gap = abs(float(objective @ (profile[1:] / UNIT)) + float(result.fun))
        require(gap < 1e-8, ("boundary LP optimum disagrees with HiGHS", gap))
        return gap


def boundary_family(depot, benchmark, n, replicate, count):
    rng = random_stream(benchmark, n, replicate, 1)
    solver = BoundaryLP(depot)
    samples, distinct = [], set()
    attempts = 0
    start = perf_counter()
    max_gap = 0.
    for i in range(count):
        tag = WEIGHT_FAMILIES[i % len(WEIGHT_FAMILIES)]
        for retry in range(1500):
            w = weights(rng, len(solver.times) - 1, tag, retry)
            p, first = solver.optimum(w)
            attempts += 1
            key = p.tobytes()
            if key not in distinct:
                distinct.add(key)
                if i < len(WEIGHT_FAMILIES):
                    max_gap = max(max_gap, solver.check_objective(w, p))
                samples.append((tag, p, first, w))
                break
        else:
            raise ArithmeticError(("insufficient distinct boundary optima", benchmark, n, replicate, i))
    info = {"boundary_attempts": attempts, "boundary_wall_s": perf_counter() - start,
            "boundary_highs_checks": min(count, len(WEIGHT_FAMILIES)), "boundary_max_objective_gap": max_gap}
    return samples, info
