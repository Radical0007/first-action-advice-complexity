"""Verify the numerical claims of the workplace study from aggregate results.

Requires the Python standard library only. Run with assertions enabled.
Optionally supply --compare DIR with regenerated outputs as in the README.
"""

import argparse
import csv
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
REGIMES = ("Nominal", "Stress-2.5x", "Stress-Derate50")
PLANS = ("published", "peak", "ramp")
RULES = ("llf", "prorated", "a4c", "portfolio")
NAMES = ("Base", "Peak", "Ramp")


def load(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["regime"], r["reference"], int(r["day"])


def same(a, b):
    return isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-7)


def comparison(days):
    lines = []
    for reg in REGIMES:
        for plan, label in zip(PLANS, NAMES):
            sub = [days[reg, plan, i] for i in range(1, 21)]
            line = {"scenario": reg, "reference": label}
            for rule in RULES:
                vals = [float(r[rule + "_online_pct"]) for r in sub]
                assert all(isfinite(x) and x >= 0 for x in vals)
                line["mean_" + rule + "_online_pct"] = format(fmean(vals), ".2f")
            for norm in ("online", "site"):
                for rule in RULES:
                    line[rule + "_" + norm + "_days"] = sum(
                        float(r[rule + "_" + norm + "_pct"]) <= 2.0 + 1e-8 for r in sub
                    )
            lines.append(line)
    return lines


def check_paired_replays(days):
    """Use the same dates to compare plans, then hold plans fixed across controllers."""
    passes = {
        k: {t for t, row in days.items() if float(row[k + "_online_pct"]) <= 2}
        for k in RULES
    }
    llf, star = passes["llf"], passes["prorated"]
    assert len(llf) == 145 and len(star) == 149
    for reg, all_three in zip(REGIMES, (13, 10, 9)):
        sets = [{i for i in range(1, 21) if (reg, p, i) in llf} for p in PLANS]
        assert len(set.union(*sets)) == 20
        assert len(set.intersection(*sets)) == all_three
    for label, extra in [("a4c", 13), ("portfolio", 17)]:
        ok = passes[label]
        assert llf <= ok and len(ok - llf) == extra
        assert len(star - ok) == 2
        assert len(ok - star) == extra - 2
    print("Verified paired online results for all 180 replays.")


def verify(folder):
    opening_slots = [
        r for r in load(HERE / "slots.csv") if r["regime"] == REGIMES[0] and r["slot"] == "0"
    ]
    assert len(opening_slots) == 20
    assert sum(int(r["live_sessions"]) for r in opening_slots) == 808
    assert sum(int(r["sessions"]) - int(r["live_sessions"]) for r in opening_slots) == 588
    assert sum(int(r["midday_arrivals"]) for r in opening_slots) == 891
    records = load(folder / "reference_days.csv")
    days = {key(r): r for r in records}
    assert len(days) == len(records) == 180
    variants = load(folder / "slack.csv")
    assert len(variants) == 180 and {key(r) for r in variants} == set(days)
    for r in variants:
        assert not set(days[key(r)]) & {k for k in r if k.endswith("_pct")}
        days[key(r)].update(r)
        if r["reference"] == "ramp" and r["regime"] in REGIMES[1:]:
            for norm in ("site", "online"):
                assert float(r["fixed_prorated_" + norm + "_pct"]) <= 2.0
        if r["reference"] == "published":
            for norm in ("site", "online"):
                assert same(r["fixed_prorated_" + norm + "_pct"], r["prorated_" + norm + "_pct"])
    for rule, misses, openings in [("prorated", 31, 7), ("level", 32, 7), ("uniform", 180, 0)]:
        assert sum(float(v[rule + "_online_pct"]) > 2.00000001 for v in variants) == misses
        base = [r for r in variants if key(r)[:2] == (REGIMES[0], PLANS[0])]
        assert sum(float(v[rule + "_cover_pct"]) <= 2 for v in base) == openings
    check_paired_replays(days)
    table = comparison(days)
    for item in table:
        for rule in RULES:
            if item["mean_" + rule + "_online_pct"] == "0.00":
                assert all(
                    float(v[rule + "_online_pct"]) < 1e-7
                    for k, v in days.items()
                    if k[:2] == (item["scenario"], PLANS[NAMES.index(item["reference"])])
                )
        if item["reference"] == "Ramp" and item["scenario"] != REGIMES[0]:
            for name in ("prorated_online_days", "prorated_site_days", "llf_site_days"):
                assert item[name] == 20
    evening = json.loads((folder / "evening.json").read_text("utf8"))
    x = evening
    assert x["day"] == 14 and x["reference"] == "ramp" and x["start_slot"] == 22
    p, q = x["ramp_kwh"], x["alternative_kwh"]
    online = x["online_kwh"]
    assert same(p[0], q[0]) and same(sum(p), sum(q))
    assert all(
        0 <= max(u, v) <= w + 1e-8 and min(u, v) >= 0 and s > w
        for u, v, w, s in zip(p, q, online, x["signal_kwh"])
    )
    lo, hi = sum(p[2:]), sum(q[2:])
    assert same(lo, sum(p) - x["rank_1800_1830_kwh"])
    assert same(hi, x["rank_1800_tail_kwh"] - p[0])
    small, large = x["remaining_kwh"]
    c = x["limit_1830_kwh"]
    assert same(small - c, lo) and same(hi, large) and large - c <= small
    gap = hi - lo - c
    assert 0.04 * sum(online[2:]) < gap < 0.02 * x["site_kwh"]
    assert same(100 * gap / (2 * sum(online[2:])), x["joint_minimum_pct"])
    assert same(x["joint_before_pct"], 0) and x["max_residual_kwh"] < 1e-8
    assert same(p[1] - x["llf_1830_kwh"], gap)
    weekday = days[REGIMES[0], "ramp", 14]
    assert same(float(weekday["llf_site_pct"]), 100 * gap / x["site_kwh"])
    assert float(weekday["portfolio_online_pct"]) < 1e-8
    reserved = json.loads((folder / "same_objective.json").read_text("utf8"))
    assert reserved["day"] == 4 and reserved["exceptional_cuts"] == 128
    assert reserved["smallest_slack_kwh"] > 14.1
    assert same(reserved["minimum_evening_kwh"], 114.84459717533353)
    cov = load(folder / "coverage.csv")
    opened = load(folder / "opening.csv")
    events = load(folder / "losses.csv")
    assert len(cov) == 60 and len(opened) == 180
    assert {key(r) for r in opened} == set(days)
    assert all(0 <= float(r["open_residual_kwh"]) < 1e-8 for r in opened)
    for r in opened:
        if r["reference"] == "published":
            for norm in ("online", "site"):
                assert same(r["fixed_" + norm + "_pct"], days[key(r)]["llf_" + norm + "_pct"])
        if r["reference"] == "ramp" and r["regime"] in REGIMES[1:]:
            assert float(r["fixed_site_pct"]) <= 2
    for p, n, b in zip(PLANS, (5, 3, 4), (1, 0, 0)):
        batch = [r for r in cov if r["reference"] == p]
        assert sorted(int(r["day"]) for r in batch) == list(range(1, 21))
        assert sum(float(r["llf_pct"]) <= 2 for r in batch) == n
        assert sum(int(r["bits"]) for r in batch) == b
        for r in batch:
            hi, lo = float(r["optimum_upper_pct"]), float(r["optimum_lower_pct"])
            assert 0 <= lo <= hi <= float(r["llf_pct"]) + 1e-7 and hi - lo < 1e-6
            assert int(r["bits"]) == int(lo > 2) == int(hi > 2)
            if not int(r["bits"]):
                continue
            assert int(r["day"]) == 4 and p == "published"
            total = float(r["window_1_kwh"]) + float(r["window_2_kwh"])
            delta = total - float(r["common_upper_kwh"])
            assert same(delta, r["required_gap_kwh"])
            allowed = float(r["allowed_gap_kwh"])
            assert delta > allowed and same(2 * delta / allowed, lo)
            assert int(r["failed_cuts_a"]) > 0 and int(r["failed_cuts_b"]) > 0
            assert float(r["largest_joint_gap_kwh"]) <= 0
    base = [r for r in cov if r["day"] == "4"]
    assert [round(float(r["p0_kw"]), 2) for r in base] == [157.31, 70.61, 70.61]
    assert [round(float(r["optimum_upper_pct"]), 2) for r in base] == [2.53, 0.66, 0.66]
    for norm, count, counts in (("online", 35, (29, 18, 23)), ("site", 22, (19, 14, 16))):
        group = [r for r in events if r["norm"] == norm]
        misses = {k for k, v in days.items() if float(v["llf_" + norm + "_pct"]) > 2 + 1e-8}
        assert len(misses) == len(group) == count
        assert {key(r) for r in group} == misses
        for r in group:
            assert 0 <= int(r["loss"]) < int(r["miss"]) <= 27
            assert float(r["error_kw"]) < 1e-7 and float(r["peak_so_far_pct"]) <= 2
            assert float(r["before_pct"]) <= 2 < float(r["after_pct"])
            best = float(r["fixed_sum_pct"])
            assert float(r["before_pct"]) <= best + 1e-7
            assert all(
                best <= float(r[k + "_pct"]) + 1e-7 for k in ("a4c", "portfolio", "prop", "after")
            )
            assert float(r["after_pct"]) <= float(days[key(r)]["llf_" + norm + "_pct"]) + 1e-7
        hist = Counter(int(r["miss"]) - int(r["loss"]) for r in group)
        assert (
            tuple(
                sum(float(r[k + "_pct"]) <= 2.0 for r in group)
                for k in ("fixed_sum", "a4c", "portfolio")
            )
            == counts
        )
        if norm == "online":
            assert hist == {1: 22, 2: 6, 3: 3, 4: 3, 8: 1}
            event = next(r for r in group if key(r) == ("Stress-2.5x", "published", 3))
            assert (int(event["loss"]), int(event["miss"])) == (16, 17)
            assert abs(float(event["a4c_pct"])) < 1e-7
        print(norm, count, "LLF losses. Same total, A4C, portfolio:", counts)
    print("Opening checks passed. 5 LLF and 19 optimized single allocations covered all plans.")
    return table


def compare(other):
    for name in ["coverage.csv", "opening.csv", "losses.csv", "reference_days.csv", "slack.csv"]:
        original = load(HERE / name)
        new = load(other / name)
        assert len(new) == len(original)
        for r, q in zip(original, new):
            assert set(r) == set(q)
            for field in r:
                if r[field] != q[field]:
                    assert same(r[field], q[field]), (name, field, r[field], q[field])
    for fn in ["evening.json", "same_objective.json"]:

        def nested(u, v):
            if isinstance(u, list):
                return len(u) == len(v) and all(nested(a, b) for a, b in zip(u, v))
            if isinstance(u, dict):
                return u.keys() == v.keys() and all(nested(a, v[k]) for k, a in u.items())
            return u == v or same(u, v)

        assert nested(
            json.loads((other / fn).read_text("utf8")), json.loads((HERE / fn).read_text("utf8"))
        ), fn
    print("Regenerated day and event summaries match the archive.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--out", type=Path, help="new file for the controller comparison")
    args = parser.parse_args()
    table = verify(args.compare or HERE)
    if args.compare:
        compare(args.compare)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="") as stream:
            w = csv.DictWriter(stream, list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    else:
        from_archive = load(HERE / "table_ii.csv")
        assert from_archive == [{k: str(v) for k, v in r.items()} for r in table]
        print("The controller comparison agrees with all nine day groups.")
