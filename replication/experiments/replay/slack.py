"""Sensitivity of opening and rolling results to three zero-index dispatch rules.

Only the sessions active in the present slot, their remaining requirements,
their reservation windows and the current request enter the allocation.
All quantities used internally are kWh. Ratings are equal within a scenario.
"""

import argparse
from pathlib import Path

from continuation import DT, case, check, np, output, peaks, plan_set, replay  # isort: skip
from common.control import fix_total, ordered_fill
from opening import Opening

RULES = ("prorated", "uniform", "level")


def allocate(kind, limit, remaining, future, request):
    hi = np.minimum(limit, remaining)
    lo = np.minimum(hi, np.maximum(0.0, remaining - future))
    total = np.clip(request, lo.sum(), hi.sum())
    if total <= lo.sum() + 1.0e-12:
        return lo
    if total >= hi.sum() - 1.0e-12:
        return hi
    if kind == "prorated":
        order = np.argsort(limit + future - remaining, kind="stable")
        x = lo + ordered_fill(hi - lo, total - lo.sum(), order)
    elif kind == "uniform":
        x = lo + (hi - lo) * ((total - lo.sum()) / (hi.sum() - lo.sum()))
    elif kind == "level":
        # Equalize next-slot slack, subject to current lower and upper bounds.
        offset = future - remaining
        knots = np.r_[offset + lo, offset + hi]
        change = np.r_[np.ones(len(lo)), -np.ones(len(lo))]
        idx = np.argsort(knots, kind="stable")
        u = knots[idx]
        slope = np.cumsum(change[idx])[:-1]
        energy = np.r_[lo.sum(), lo.sum() + np.cumsum(slope * np.diff(u))]
        j = np.searchsorted(energy, total, side="right") - 1
        check(0 <= j < len(slope) and slope[j] > 0, "water level")
        level = u[j] + (total - energy[j]) / slope[j]
        x = np.clip(level - offset, lo, hi)
    else:
        raise ValueError(kind)
    y = fix_total(x, total, lo, hi)
    check(abs(y.sum() - total) < 1.0e-9, "attainable total")
    return y


def dispatch_day(kind, cap, demand, p):
    x = np.zeros_like(cap.T)
    rest = demand.copy()
    for t, power in enumerate(p):
        active = cap[:, t] > 0.0
        if not np.any(active):
            continue
        future = cap[active, t + 1 :].sum(axis=1)
        x[t, active] = allocate(kind, cap[active, t], rest[active], future, power)
        rest = np.maximum(0.0, rest - x[t])
    check(
        max(abs(demand - x.sum(axis=0)).max(), np.max(-x), np.max(x - cap.T)) < 1.0e-8,
        "physical limits",
    )
    return x


def run(source):
    rows = []
    for regime in replay.REGIMES:
        for i in range(20):
            cap, d, shape, f = case(source, i, regime)
            c = replay.CAP_KW * DT * f
            norms = {"online": cap.sum(axis=0), "site": np.full(len(shape), 52 * c)}
            for tag, p, locked, _ in plan_set(cap, d, shape):
                item = {"regime": regime, "day": i + 1, "reference": tag}
                opening = Opening(cap, d, p[0], c) if regime == replay.REGIMES[0] else None
                for rule in RULES:
                    x = dispatch_day(rule, cap, d, p)
                    for norm, w in norms.items():
                        item[rule + "_" + norm + "_pct"] = 100 * max(peaks(x, p, w))
                    if rule == "prorated":
                        y = x if tag == "published" else dispatch_day(rule, cap, d, locked)
                        for norm, w in norms.items():
                            item["fixed_prorated_" + norm + "_pct"] = 100 * max(
                                peaks(y, locked, w)
                            )
                    score = ""
                    if opening is not None:
                        first = opening.project(x[0, opening.open])
                        score = float(100 * opening.worst(first))
                    item[rule + "_cover_pct"] = score
                rows.append(item)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    output(args.out, run(args.source))
