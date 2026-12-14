"""Cover all primary minimizers at the fourth day's Base opening request.

The other 19 days already have a single allocation covering the entire
physical plan set. Restricting the set to plans of equal primary cost can
therefore change the answer on at most one date.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from continuation import DT, LP, case, check, replay
from opening import NOMINAL, Fit, Opening, bits

HERE = Path(__file__).resolve().parent


def feasible_deficit(f, allocations, signal):
    """Upper bound the optimum by an exactly feasible schedule in integer units."""
    first = f.project(allocations[f.open, 0])
    col = dict(zip(f.open, first))
    agg = [0] * (f.t + 1)
    for i, (d, c) in enumerate(zip(f.need, f.cap)):
        x = [col.get(i, 0)]
        x.extend(min(h, max(0, round(v * f.scale))) for v, h in zip(allocations[i, 1:], c[1:]))
        delta = d - sum(x)
        for k in range(1, len(c)):
            dx = max(-x[k], min(c[k] - x[k], delta))
            delta -= dx
            x[k] += dx
        check(sum(x) == d and all(0 <= v <= w for v, w in zip(x, c)), "physical witness")
        agg = [u + v for u, v in zip(agg, x)]
    check(agg[0] == f.p, "fixed request")
    return sum(max(0, s - y) for s, y in zip(signal, agg))


def restricted(source):
    cap, d, shape, factor = case(source, 3, NOMINAL)
    p, x, s, err, _ = LP(cap).project(d, shape)
    f = Opening(cap, d, p[0], replay.CAP_KW * DT * factor)
    signal = [f.units(v) for v in s]
    deficit = feasible_deficit(f, x, signal)
    check(abs((2 * deficit + sum(f.need) - sum(signal)) / f.scale - err) < 1e-8, "primary cost")
    a = Fit(f).run("late")
    failed = f.all_failures(a)
    check(len(failed) == 128, "failing cuts for the unrestricted family")
    evening = list(range(21, 28))
    reserve = sum(signal[k] for k in evening) - deficit
    margins = []
    for mask, gap in failed.items():
        chosen = [j + 1 for j, v in enumerate(bits(mask, f.t)) if v]
        k = chosen[0]
        check(1 <= k <= 8 and all(v >= 24 for v in chosen[1:]), "cut structure")
        # In every minimizer, at least reserve must fall in the evening.
        # Therefore P(k) <= D({0,k} union evening) - p0 - reserve.
        power = sum(
            min(energy, c[0] + c[k] + sum(c[t] for t in evening))
            for energy, c in zip(f.need, f.cap)
        )
        upper = power - f.p - reserve + f.rank(mask ^ (1 << (k - 1)))
        # gap = 50*(R(J) - U_a(J)) in the integer representation.
        margin = 50 * (f.rank(mask) - upper) - gap
        check(margin > 0, "restricted-plan violation")
        margins.append(margin)
    # Independent LP-based construction of the two different exact physical
    # maximizers is in small_cases.py. The bounds here cover every primary
    # minimizer, including any that were not observed in the replays.
    return {
        "day": 4,
        "reference": "published",
        "opening_kw": p[0] / DT,
        "exceptional_cuts": len(failed),
        "evening_from": evening[0],
        "deficit_bound_kwh": deficit / f.scale,
        "minimum_evening_kwh": reserve / f.scale,
        "smallest_slack_kwh": float(Fraction(min(margins), 50 * f.scale)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    summary = restricted(args.source)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as out:
            out.write(json.dumps(summary, indent=2) + "\n")
    else:
        check(
            summary == json.loads((HERE / "same_objective.json").read_text("utf8")),
            "restricted coverage",
        )
    print(summary)
