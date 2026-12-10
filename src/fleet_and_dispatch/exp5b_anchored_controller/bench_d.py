"""Public-state stress families to separately exercise H and L ordering."""
import numpy as np

from common.benchmarks import Depot, MASTER_SEED, UNIT, boundary_family
from common.io import require

from .anchored import split


TAGS = ("D-H", "D-L", "D-LH")


def make_d(tag, n, replicate):
    rng = np.random.default_rng([MASTER_SEED, 73, TAGS.index(tag), n, replicate])
    count_h = round(n * {"D-H": .8, "D-L": 0., "D-LH": .45}[tag])
    count_l = round(n * {"D-H": 0., "D-L": .8, "D-LH": .45}[tag])
    group = rng.permutation(np.r_[np.full(count_h, 2), np.ones(count_l, dtype=int),
                                  np.zeros(n - count_h - count_l, dtype=int)])
    ends = rng.integers(6, 25, n)
    rated = rng.choice([7.2, 11.0, 22.0], size=n, p=[.35, .40, .25])
    short = rng.integers(1, 4, n)
    moderate = (ends + 1) * rng.uniform(.38, .62, n)
    slots = np.select([group == 2, group == 1], [ends + 1 - short, short], default=moderate)
    cap = np.rint(rated * UNIT).astype(np.int64)
    d = np.rint(slots * cap).astype(np.int64)
    lo = np.maximum(0, d - ends * cap).sum()
    hi = np.minimum(cap, d).sum()
    p0 = int(round(lo + rng.uniform(.40, .60) * (hi - lo)))
    v, m, h, window, fixed, classes, k = split(cap / UNIT, ends, d / UNIT)
    actual = [int(np.sum((v[:n] > 0) & (classes[:n] == c))) for c in range(4)]
    require(np.all(classes[:n][group == 2] == 2) and np.all(classes[:n][group == 1] == 1),
            "stress cohorts missed their intended virtual class")
    meta = {"challenge_h": count_h, "challenge_l": count_l, "public_K": k,
            "first_virtual_task_classes": dict(zip(("S", "L", "H", "M"), actual)),
            "mean_utilization": float(np.mean(d / (cap * (ends + 1)))),
            "cohort_h_mean_utilization": float(np.mean((d / (cap * (ends + 1)))[group == 2])) if count_h else None,
            "challenge_car_groups": group.tolist()}
    return Depot(cap, ends, d, p0), meta


def boundary_d(tag, n, replica, depot):
    return boundary_family(depot, "A", n, 100 + 20 * TAGS.index(tag) + replica, 60)
