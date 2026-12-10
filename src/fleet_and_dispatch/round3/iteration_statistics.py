"""Count Dinkelbach passes on the public, deterministic joint-latency benchmark."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from common.benchmarks import UNIT, boundary_family, make_depot
from common.io import REPO, ROOT, read_json, require, write_json
from common.transport import Transport, minimax
from fleet_and_dispatch.round3.menus import A4C, ENERGY, build


def calculate():
    trials = read_json(REPO / "results" / "joint_latency_trials.json")
    grouped = defaultdict(list)
    for row in trials:
        grouped[row["n"], row["replicate"]].append(row)
    by_size = defaultdict(list)
    max_gap = 0.
    for (n, replicate), rows in sorted(grouped.items()):
        fleet = make_depot("A", n, replicate)
        cap, end, demand = fleet.caps / UNIT, fleet.ends, fleet.demands / UNIT
        menu = build(A4C, cap, end, demand, fleet.p0 / UNIT, 3, ENERGY)
        energy = np.maximum(0., demand - menu)
        model = Transport(cap, end, 24)
        ranks = model.rank_terms(energy)
        profiles, _ = boundary_family(fleet, "A", n, replicate, len(rows))
        for profile, row in zip(profiles, rows, strict=True):
            target = np.repeat((profile[1][1:] / UNIT)[None], len(menu), axis=0)
            counts = np.zeros((3, len(menu)), dtype=int)
            scores = minimax(model.online, ranks, energy.sum(axis=1), target, iteration_counts=counts)
            gap = float(np.max(abs(scores - row["scores"])))
            require(gap < 1e-10, "seeded input failed to reproduce an archived score")
            max_gap = max(max_gap, gap)
            by_size[n].extend(counts.T.tolist())
    stats = []
    for n, values in [*sorted(by_size.items()), ("all", sum(by_size.values(), []))]:
        a = np.asarray(values)
        row = {"n": n, "candidates": len(a)}
        # Each direction also evaluates its final stopping test. Both use one vectorized DP pass.
        for label, v in [("joint_passes", a[:, 0]), ("direction_0_updates", a[:, 1]),
                         ("direction_1_updates", a[:, 2]), ("directional_tests", a[:, 1:].sum(axis=1) + 2)]:
            row[label + "_mean"] = float(v.mean())
            row[label + "_max"] = int(v.max())
        stats.append(row)
    return {"source": "Instrumented replay of the archived six-target fleets, with original scores checked.",
            "groups": stats, "max_score_difference": max_gap}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        expected = read_json(REPO / "results" / "iteration_statistics.json")
        require(result["groups"] == expected["groups"], "iteration summaries differ")
        print("Iteration statistics match the archived-input replay.")
    else:
        dest = ROOT / "diagnostics" / "iteration_statistics.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_json(dest, result)
        print("Wrote runs/diagnostics/iteration_statistics.json")
