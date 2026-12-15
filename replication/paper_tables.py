"""Reproduce Section VII and Table II from the public experiment records.

This summary uses the standard library. The separate verification programs
check the certificates that underlie the columns. No session data are needed.
"""

import argparse
import csv
from decimal import Decimal as D
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CERT = HERE / "certification"
WORK = HERE / "experiments" / "replay"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def by_fleet(path):
    table = rows(path)
    indexed = {r["fleet"]: r for r in table}
    assert len(indexed) == len(table) == 40
    return indexed


def fleets():
    train = by_fleet(HERE / "experiments" / "menus" / "results" / "certificates.csv")
    assert {k: int(r["locked_training_pass"]) for k, r in train.items() if r["locked_training_pass"] != "50"} == {"A105": 46}
    exact = by_fleet(CERT / "exact_tracking.csv")
    fit = by_fleet(CERT / "selection.csv")
    full = by_fleet(CERT / "continuum" / "cover.csv")
    assert exact.keys() == full.keys() == fit.keys()
    minimum = {k: int(r["bits"]) for k, r in full.items()}
    for k, r in exact.items():
        assert minimum[k] == int(r["bits_at_2pct"])
        assert minimum[k] == (int(full[k]["universal_min"]) - 1).bit_length()
        assert int(r["exact_bit_lower_bound"]) == (int(r["incompatible_plans"]) - 1).bit_length()
    passed = {k for k, r in fit.items() if int(r["selected"]) == 450}
    certified = {k for k, r in full.items() if int(r["rounded_original_covers_all"])}
    one_bit = {k for k, b in minimum.items() if b == 1}
    failed = [450 - int(r["selected"]) for r in fit.values() if int(r["selected"]) < 450]
    assert (len(failed), min(failed), max(failed)) == (7, 1, 19)
    assert certified <= passed
    assert (len(passed), len(certified), len(one_bit), len(one_bit & passed)) == (33, 27, 33, 29)
    assert all(fit[k]["entries"] == "2" and minimum[k] == 1 for k in passed - certified)
    assert [k for k, b in minimum.items() if b == 2] == ["A106"]
    assert int(fit["A106"]["selected"]) == 449 and int(exact["A106"]["incompatible_plans"]) == 8624
    assert min(int(r["exact_bit_lower_bound"]) for r in exact.values()) == 6
    assert sum(int(r["selected"]) for r in fit.values()) == 17936
    p = json.loads((CERT / "continuum/three_plans.json").read_text("utf8"))["plans"]
    assert len(p) == 3 and {plan[0] for plan in p} == {int(exact["A106"]["p0_ticks"])}
    assert tuple(f"{value / 10000:.2f}" for value in (p[0][0], p[0][3], p[2][3])) == ("344.02", "864.63", "1.74")
    print("Group | fleets | least exact lower bound | bits at 2% (0/1/2) | passed all tests | fit covers all")
    for group in ("A", "B", ""):
        keys = {k for k in exact if k.startswith(group)}
        lower = min(int(exact[k]["exact_bit_lower_bound"]) for k in keys)
        counts = [sum(minimum[k] == b for k in keys) for b in range(3)]
        assert sum(counts) == len(keys)
        if not group:
            assert counts == [6, 33, 1]
        print(group or "All", len(keys), lower, counts, len(keys & passed), len(keys & certified), sep=" | ")
    print("All tests passed but full coverage failed:", ", ".join(sorted(passed - certified)))
    print("One-bit fleets passing all fitted-menu tests:", len(one_bit & passed))


def rounded(col, op):
    low, high = (op(D(r["optimum_" + end + "_pct"]) for r in col) for end in ("lower", "upper"))
    result = format(low, ".2f")
    assert low <= high and result == format(high, ".2f")
    return result


def openings():
    tested = rows(WORK / "coverage.csv")
    opt = json.loads((WORK / "same_objective.json").read_text(encoding="utf-8"))
    dates = [r["date"] for r in rows(WORK / "slots.csv") if r["regime"] == "Nominal" and int(r["slot"]) == 0]
    assert len(tested) == 60 and len(set(dates)) == len(dates) == 20
    assert dates[3] == "2019-09-09" and dates[13] == "2019-09-30"
    observed = [r for r in rows(WORK / "opening.csv") if r["regime"] == "Nominal" and r["reference"] == "published"]
    assert sorted(int(r["day"]) for r in observed) == list(range(1, 21))
    assert max(abs(D(r["open_residual_kwh"])) for r in observed) < D("1e-8")
    # All but one row admit a single opening allocation over the larger set.
    # The one exception uses the minimum-evening-energy certificate.
    exceptions = [r for r in tested if int(r["bits"]) != 0]
    assert len(exceptions) == 1
    e = exceptions[0]
    assert e["reference"] == opt["reference"] == "published"
    assert int(e["day"]) == opt["day"] == 4 and int(e["bits"]) == 1
    assert D(e["p0_kw"]) == D(str(opt["opening_kw"]))
    assert opt["exceptional_cuts"] == int(e["failed_cuts_a"]) == 128
    assert int(e["failed_cuts_b"]) == 2414 and opt["smallest_slack_kwh"] > 0
    assert D(e["required_gap_kwh"]) > D(e["allowed_gap_kwh"])
    assert D(e["largest_joint_gap_kwh"]) <= 0
    table, llf = [], []
    for name, tag in (("Base", "published"), ("Peak", "peak"), ("Ramp", "ramp")):
        group = [r for r in tested if r["reference"] == tag]
        assert sorted(int(r["day"]) for r in group) == list(range(1, 21))
        for r in group:
            lower, upper = D(r["optimum_lower_pct"]), D(r["optimum_upper_pct"])
            assert lower <= upper and (upper <= 2 or lower > 2)
            assert (upper <= 2) == (int(r["bits"]) == 0)
            if r["day"] == "4":
                assert format(D(r["p0_kw"]), ".2f") == ("157.31" if tag == "published" else "70.61")
        all_plans = sum(int(r["bits"]) == 0 for r in group)
        optimal = all_plans + int(e in group)
        llf.append(sum(D(r["llf_pct"]) <= 2 for r in group))
        table.append((name, rounded(group, median), rounded(group, max), all_plans, optimal))
    assert table == [
        ("Base", "0.84", "2.53", 19, 20),
        ("Peak", "0.84", "1.17", 20, 20),
        ("Ramp", "0.84", "1.42", 20, 20),
    ]
    assert llf == [5, 3, 4]
    print("Opening LLF covers every feasible plan at 2% (Base, Peak, Ramp):", llf)
    print("Table II. The same 20 dates occur in every row.")
    print("Reference | median (%) | maximum (%) | all plans at 2% | primary optima at 2%")
    for line in table:
        print(*line, sep=" | ")
    return table


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep the checks active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write the opening table as CSV")
    args = parser.parse_args()
    fleets()
    table = openings()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["opening", "median_pct", "max_pct", "days_all_plans_at_2pct", "days_optimal_at_2pct"])
            writer.writerows(table)


if __name__ == "__main__":
    main()
