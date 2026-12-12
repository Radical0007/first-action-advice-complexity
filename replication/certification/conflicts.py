"""Recalculate the 37 Appendix E inequalities from EV data and two slot masks."""

import csv
import json
from fractions import Fraction
from pathlib import Path
from independent_pairs.verify_pairs import Fleet, physical, plan_sum

HERE = Path(__file__).resolve().parent


def check(f, label, p, q, J, L):
    physical(f, p)
    physical(f, q)

    def weight(mask):
        total = sum(v * (mask & ((1 << t) - 1)).bit_count() for v, _, t in f.ev)
        return min(total, sum(f.C[1:]) - total)

    H = 0
    for v, d, t in f.ev:
        mask = (1 << t) - 1
        A, B = v * (J & mask).bit_count(), v * (L & mask).bit_count()
        lo, hi = max(0, d - t * v), min(v, d)
        H += min(hi + A + B, d + min(A, B), 2 * d - lo)
    delta = f.p + plan_sum(p, J) + plan_sum(q, L) - H
    width = weight(J) + weight(L)
    if not (width > 0 and 50 * delta > width):
        raise ArithmeticError((f.tag, label, delta, width))
    return dict(
        fleet=f.tag,
        pair=label,
        J=J,
        L=L,
        delta_ticks=delta,
        weight_ticks=width,
        margin_times_50_ticks=50 * delta - width,
        ratio=str(Fraction(delta, width)),
    )


def main():
    reports = json.loads((HERE / "independent_pairs/results.json").read_text())["fleets"]
    rows = []
    for tag, summary in sorted(reports.items()):
        if summary["minimum"] == 1:
            continue
        f = Fleet(tag)
        z = summary["one_entry_excluded"]
        if "training_indices" in z:
            i, j = z["training_indices"]
            p, q = f.train[i], f.train[j]
            label = f"training {i} and {j}"
        else:
            p, q = z["plans"]
            label = "prefix plans"
        reach = set(z["obstruction"]["reachable"])
        J = sum(1 << (t - 1) for t in range(1, f.T + 1) if f"p{t}" in reach)
        L = sum(1 << (t - 1) for t in range(1, f.T + 1) if f"q{t}" not in reach)
        rows.append(check(f, label, p, q, J, L))
    assert len(rows) == 34 and sum(x["pair"].startswith("training") for x in rows) == 32
    lower = min(Fraction(x["ratio"]) for x in rows)
    assert lower > Fraction(20095, 10**6)
    print("34 conflicting pairs. Smallest common-tolerance lower bound (%):", float(100 * lower))
    f = Fleet("A106")
    p = json.loads((HERE / "continuum/three_plans.json").read_text())["plans"]
    A, B, C = (
        sum(1 << (v - 1) for v in slots)
        for slots in ([2, 3, 5, *range(8, 25)], [*range(1, 8), *range(18, 22), 24], range(4, 25))
    )
    for i, j, J, L in [(0, 1, A, B), (0, 2, 6, C), (1, 2, B, C)]:
        assert plan_sum(p[i], J) == f.rank(J) and plan_sum(p[j], L) == f.rank(L)
        rows.append(check(f, f"Fig. 2, plans {i + 1} and {j + 1}", p[i], p[j], J, L))
    assert [(x["delta_ticks"], x["weight_ticks"]) for x in rows[-3:]] == [
        (1643032, 82077000),
        (918468, 44315000),
        (2044155, 77491000),
    ]
    for x in rows[-3:]:
        print(x["pair"], x["delta_ticks"] / 10000, ">", x["weight_ticks"] / 500000)
    with (HERE / "conflicts.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
