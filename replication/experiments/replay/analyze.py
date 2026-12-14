"""Recompute the Base rows, the switch analysis and the numerical workday examples."""

from pathlib import Path
from collections import defaultdict
import csv
import argparse
import numpy as np

HERE = Path(__file__).resolve().parent
SCENARIOS = ["Nominal", "Stress-2.5x", "Stress-Derate50"]
POLICIES = ["llf", "first", "a4c", "portfolio"]
# Each row lists four mean peaks, four day counts and the LLF-A4C contrast and interval.
PUBLISHED = {
    "site": [
        [0.260, 0.014, 0.014, 0.000, 19, 20, 20, 20, 0.25, 0.00, 0.63],
        [2.328, 2.186, 1.564, 1.123, 11, 13, 14, 17, 0.76, 0.11, 1.48],
        [2.065, 1.842, 1.265, 1.146, 12, 14, 15, 16, 0.80, 0.20, 1.54],
    ],
    "online": [
        [2.54, 0.10, 0.49, 0.00, 17, 20, 19, 20, 2.05, 0.00, 4.79],
        [9.51, 9.92, 10.99, 7.99, 11, 12, 13, 13, -1.47, -6.82, 1.92],
        [9.25, 12.84, 12.72, 13.66, 10, 11, 12, 10, -3.47, -12.20, 4.40],
    ],
}


def run(source, outfile):
    by_day = defaultdict(list)
    cases = {}
    with source.open(encoding="utf8", newline="") as fp:
        for record in csv.DictReader(fp):
            row = {
                k: v if k in ("regime", "date", "grid_date", "time_local") else float(v)
                for k, v in record.items()
            }
            by_day[row["regime"], row["date"]].append(row)
            cases[row["regime"], row["date"], row["time_local"]] = row
    dates = sorted({key[1] for key in by_day})
    assert len(by_day) == 60 and len(dates) == 20 and len(cases) == 1680
    table = []
    for j, scenario in enumerate(SCENARIOS):
        days = [sorted(by_day[scenario, date], key=lambda x: x["slot"]) for date in dates]
        assert [
            sum(day[0][k] for day in days)
            for k in ("sessions", "midday_arrivals", "clipped_sessions")
        ] == [1396, 891, [0, 537, 418][j]]
        assert sum(row["online_kw"] > 0 for day in days for row in day) == 550
        switches = []
        for day in days:
            assert [r["slot"] for r in day] == list(range(28))
            times = [r["slot"] for r in day if r["a4c_code"]]
            switches.append(len(times))
            assert [r["slot"] for r in day if r["apply_first"]] == times[:1]
            for r in day:
                for key in POLICIES:
                    x = np.clip(r["target_kw"], r[key + "_lo_kw"], r[key + "_hi_kw"])
                    assert abs(x - r[key + "_kw"]) < 1e-8
                if len(times) <= 1:
                    assert abs(r["first_kw"] - r["a4c_kw"]) < 1e-8
                if not times:
                    assert abs(r["first_kw"] - r["llf_kw"]) < 1e-8
        if j:
            assert sum(switches) == [0, 23, 22][j] and sum(x > 1 for x in switches) == 7
        draws = np.random.default_rng([20261209, 85, j, 3, 0]).integers(20, size=(10000, 20))
        for measure in ("site", "online"):
            peaks = np.array(
                [
                    [
                        max(
                            100 * abs(r[k + "_kw"] - r["target_kw"]) / r[measure + "_kw"]
                            for r in day
                            if r[measure + "_kw"] > 0
                        )
                        for day in days
                    ]
                    for k in POLICIES
                ]
            )
            means = peaks.mean(axis=1)
            hits = peaks <= 2 + 1e-10
            diff = peaks[0] - peaks[2]
            ci = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
            result = [
                *np.round(means, 3 if measure == "site" else 2),
                *hits.sum(axis=1),
                *np.round([diff.mean(), *ci], 2),
            ]
            assert result == PUBLISHED[measure][j], (measure, scenario, result)
            if j and measure == "site":
                assert round(100 * diff.mean() / means[0]) == [0, 33, 39][j]
                retained = 100 * (means[0] - means[1]) / diff.mean()
                assert round(retained, 1) == [0, 18.6, 27.9][j]
                assert not np.any(hits[0] & ~(hits[1] & hits[2]))
            if j and measure == "online":
                assert not np.any(hits[0] & ~hits[2])
                assert [dates[i] for i, x in enumerate(diff) if x < -1e-8] == [
                    "2019-09-03",
                    "2019-09-11",
                    "2019-09-13",
                ]
            table.append([measure, scenario, *result])
    a = cases["Stress-2.5x", "2019-09-06", "15:00"]
    b = cases["Stress-2.5x", "2019-09-06", "15:30"]
    assert (
        a["apply_first"]
        and sum(bool(v["a4c_code"]) for v in by_day["Stress-2.5x", "2019-09-06"]) == 1
    )
    assert [
        round(r, 1) for r in [a["target_kw"], b["target_kw"], b["llf_hi_kw"], b["a4c_hi_kw"]]
    ] == [165.4, 255.8, 247.1, 261.7]
    assert [b[k] for k in ["live_sessions", "llf_finished", "a4c_finished"]] == [48, 4, 1]
    late = cases["Stress-2.5x", "2019-09-11", "20:30"]
    early = cases["Stress-2.5x", "2019-09-11", "16:00"]
    assert round(early["a4c_kw"] - early["target_kw"], 1) == 44.8
    loss = late["target_kw"] - late["a4c_kw"]
    assert [
        late["live_sessions"],
        late["a4c_finished"],
        round(loss, 1),
        round(100 * loss / late["online_kw"], 1),
        round(100 * loss / late["site_kw"], 2),
        round(late["online_kw"], 2),
    ] == [2, 1, 4.4, 57.4, 1.27, 7.67]
    day = by_day["Stress-Derate50", "2019-09-23"]
    assert sum(bool(r["a4c_code"]) for r in day) == 4
    assert [
        round(max(100 * abs(r[k + "_kw"] - r["target_kw"]) / r["site_kw"] for r in day), 2)
        for k in POLICIES[:3]
    ] == [6.54, 6.58, 0.79]
    slot = cases["Stress-Derate50", "2019-09-23", "17:00"]
    assert [round(slot[k + "_kw"] - slot["target_kw"], 2) for k in ("first", "a4c")] == [
        11.39,
        1.37,
    ]
    with outfile.open("w", encoding="utf8", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(
            [
                "denominator",
                "scenario",
                *[k + "_pct" for k in POLICIES],
                *[k + "_days" for k in POLICIES],
                "llf_minus_a4c_pp",
                "ci_low_pp",
                "ci_high_pp",
            ]
        )
        w.writerows(sorted(table, key=lambda r: (r[0] == "online", SCENARIOS.index(r[1]))))
    print("PASS. Six rows, paired bootstrap intervals, switch counts and workday examples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "slots.csv")
    parser.add_argument("--out", type=Path, default=HERE / "table.csv")
    args = parser.parse_args()
    run(args.input, args.out)
