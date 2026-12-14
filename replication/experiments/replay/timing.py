"""Measure repeated dispatch and static certificate checks on the local machine.

Use --source to include the workplace replays. Elapsed times are descriptive,
not part of the numerical assertions. Each timed replay includes the complete
aggregation/dispatch routine for one controller with a precomputed target.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from continuation import DT, case, check, load, np, peaks, plan_set, replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def static(count):
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "copy"
        import shutil

        shutil.copytree(ROOT / "certification", dest / "certification")
        shutil.copytree(ROOT / "experiments" / "menus", dest / "experiments" / "menus")
        for _ in range(count):
            start = perf_counter()
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "independent_pairs/verify_pairs.py"],
                stdout=subprocess.DEVNULL,
                cwd=dest / "certification",
                check=True,
            )
            samples.append(perf_counter() - start)
    return samples


def dispatch(source, count):
    records = {
        (x["regime"], int(x["day"]), x["reference"]): x for x in load(HERE / "reference_days.csv")
    }
    inputs = []
    for regime in replay.REGIMES:
        for i in range(20):
            cap, d, shape, scale = case(source, i, regime)
            rates = np.full(len(d), replay.CAP_KW * DT * scale)
            for tag, p, _, _ in plan_set(cap, d, shape):
                inputs.append((cap, d, p, rates, records[regime, i + 1, tag]))
    active = sum(int((cap.sum(axis=0) > 0).sum()) for cap, *_ in inputs)
    check(active == 4950, "active slots")
    methods = list(zip(("a4c", "portfolio"), replay.METHODS[1:]))
    elapsed = {k: [] for k, _ in methods}
    calls = {k: [] for k, _ in methods}
    for it in range(count):
        for name, rule in methods[:: 1 if it % 2 == 0 else -1]:
            total = 0.0
            lp = 0
            for cap, d, p, rates, ref in inputs:
                start = perf_counter()
                out, meta = replay.dynamic(
                    cap, d, p, rates, [rule], 52 * rates[0] / DT, slot_hours=DT
                )
                total += perf_counter() - start
                lp += meta["score_calls"]
                x = out["plans"][0, 0]
                check(
                    abs(
                        max(peaks(x, p, cap.sum(axis=0))) * 100 - float(ref[name + "_online_pct"])
                    )
                    < 1e-8,
                    "changed replay",
                )
            elapsed[name].append(total * 1000 / active)
            calls[name].append(lp)
            print(it + 1, name, elapsed[name][-1], "ms, LP calls", lp, flush=True)
    return {"ms_per_active_slot": elapsed, "lp_calls": calls, "slots": active}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("The repeat count must be positive.")
    result = {"pair_audit_seconds": static(args.repeats)}
    if args.source:
        result.update(dispatch(args.source, args.repeats))
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as fp:
            fp.write(json.dumps(result, indent=2) + "\n")
    print(result)
