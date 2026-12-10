"""Run and aggregate the synthetic controller protocols."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.benchmarks import MASTER_SEED, UNIT, boundary_family, make_depot, random_stream
from common.control import MENU_TYPES, ROLL_METHODS, SINGLE_METHODS, rollout_static, single_step
from common.io import Timer, read_json, write_csv, write_json, ROOT
from common.statistics import rates


OUT = ROOT / "exp5_controller"


def compute(tag, n, replicate, smoke):
    clock = Timer()
    raw = OUT / ("smoke" if smoke else "raw")
    name = f"{tag}_n{n}_r{replicate:02}"
    j_path, a_path = raw / f"{name}.json", raw / f"{name}.npz"
    if j_path.exists() and a_path.exists():
        return read_json(j_path)
    fleet = make_depot(tag, n, replicate)
    count = 6 if smoke else 50
    sample, boundary = boundary_family(fleet, tag, n, replicate, count)
    profile = np.stack([s[1] for s in sample])
    target = profile / UNIT
    c, d = fleet.caps / UNIT, fleet.demands / UNIT
    one_timer = Timer()
    errors, choices, actions, timings, proof = single_step(c, fleet.ends, d, target,
                                                          random_stream(tag, n, replicate, 2))
    stats = {
        "record_id": name, "benchmark": tag, "n": n, "replicate": replicate, "fleet": fleet.compact(),
        "single": {"count": count, "menu_sizes": [timings[key]["menu_size"] for key in SINGLE_METHODS],
                   "menu_build_ms": [timings[key]["build_ms"] for key in SINGLE_METHODS],
                   "resources": one_timer.read(), "score_proof": proof},
        "boundary": boundary, "weight_families": [s[0] for s in sample], "failures": 0,
    }
    arrays = {
        "profile_units": profile, "source_first_units": np.stack([s[2] for s in sample]),
        "weights": np.stack([s[3] for s in sample]),
        "single_minimax_errors": np.stack([errors[key] for key in SINGLE_METHODS]),
        "single_indices": np.stack([choices[key] for key in SINGLE_METHODS]),
        **{f"actions_{i}": actions[key] for i, key in enumerate(SINGLE_METHODS) if key in actions},
    }
    if n in (32, 100):
        roll_timer = Timer()
        number = 3 if smoke else 30
        peak, rmse, elapsed, relative, plans, validation = rollout_static(c, fleet.ends, d, target[:number])
        arrays.update({"rolling_peak": peak, "rolling_rmse": rmse, "rolling_relative": relative,
                       "rolling_plans": plans})
        stats["rolling"] = {"count": number, "method_elapsed_s": elapsed.tolist(),
                            "resources": roll_timer.read(), **validation}
    np.savez_compressed(a_path, **arrays)
    stats["resources"] = clock.read()
    write_json(j_path, stats)
    return stats


def combine(reports, timer):
    grouped = {}
    for report in reports:
        grouped.setdefault((report["benchmark"], report["n"]), []).append(report)
    one_rows, roll_rows = [], []
    for (tag, n), group in sorted(grouped.items()):
        arrays = []
        for record in group:
            with np.load(OUT / "raw" / f"{record['record_id']}.npz") as archive:
                arrays.append({key: archive[key] for key in ("single_minimax_errors", "rolling_peak", "rolling_rmse")
                               if key in archive})
        one = np.concatenate([x["single_minimax_errors"] for x in arrays], axis=1)
        for i, (method, bits) in enumerate(SINGLE_METHODS):
            builds = [x["single"]["menu_build_ms"][i] for x in group]
            sizes = [x["single"]["menu_sizes"][i] for x in group]
            one_rows.append({
                "benchmark": tag, "n": n, "method": method, "bits": bits,
                "fleets": len(group), "scenarios": one.shape[1], **rates(one[i]),
                "mean_menu_build_ms": None if bits is None else float(np.mean(builds)),
                "mean_effective_menu_size": None if bits is None else float(np.mean(sizes)),
                "min_effective_menu_size": None if bits is None else min(sizes),
                "full_budget_fleets": None if bits is None else sum(size == 2**bits for size in sizes),
                "failures": 0,
            })
        if "rolling" in group[0]:
            peak = np.concatenate([x["rolling_peak"] for x in arrays], axis=1)
            rmse = np.concatenate([x["rolling_rmse"] for x in arrays], axis=1)
            ticks = sum(x["rolling"]["active_slots"] * x["rolling"]["count"] for x in group)
            for i, (method, bits) in enumerate(ROLL_METHODS):
                roll_rows.append({
                    "benchmark": tag, "n": n, "method": method, "bits_per_slot": bits,
                    "fleets": len(group), "trajectories": peak.shape[1], **rates(peak[i]),
                    "mean_trajectory_rmse": float(rmse[i].mean()),
                    "mean_step_ms": 1000 * sum(x["rolling"]["method_elapsed_s"][i] for x in group) / ticks,
                    "mean_effective_menu_size": float(np.mean([x["rolling"]["effective_menu_mean"][i] for x in group])),
                    "full_delivery_trajectories": peak.shape[1],
                    "max_delivery_residual": max(x["rolling"]["max_delivery_residual"] for x in group),
                    "failures": 0,
                })
    write_csv(OUT / "pareto_single_step.csv", one_rows)
    write_csv(OUT / "ablation_menu_structure.csv", [row for row in one_rows if row["method"] in MENU_TYPES])
    write_csv(OUT / "receding_horizon_results.csv", roll_rows)
    rolls = [r["rolling"] for r in reports if "rolling" in r]
    one = [r["single"] for r in reports]
    write_json(OUT / "controller_summary.json", {
        "seed": MASTER_SEED, "single_fleets": len(one), "single_scenarios": sum(x["count"] for x in one),
        "single_method_scenario_evaluations": sum(x["count"] for x in one) * len(SINGLE_METHODS),
        "rolling_fleets": len(rolls), "rolling_scenarios": sum(x["count"] for x in rolls),
        "full_delivery_trajectories": sum(x["full_delivery_trajectories"] for x in rolls),
        "rolling_method_slot_calls": sum(x["total_method_slot_calls"] for x in rolls),
        "direct_primal_lp_checks": sum(x["score_proof"]["direct_lp_checks"] for x in one),
        "max_projected_vs_primal_lp_gap": max(x["score_proof"]["max_direct_lp_difference"] for x in one),
        "max_single_first_action_residual": max(x["score_proof"]["max_first_action_residual"] for x in one),
        "max_rolling_delivery_residual": max(x["max_delivery_residual"] for x in rolls),
        "resources": {**timer.read(), "worker_cpu_s": sum(x["resources"]["process_cpu_s"] for x in reports),
                      "worker_wall_s_sum": sum(x["resources"]["wall_s"] for x in reports)},
        "failures": 0, "single_methods": SINGLE_METHODS, "rolling_methods": ROLL_METHODS,
        "scoring": "Time-subset projection of the minimax LP, evaluated in double precision and "
                   "cross-checked against sparse HiGHS primal LPs.",
        "single_step": one_rows, "rolling": roll_rows,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    timer = Timer()
    (OUT / ("smoke" if args.smoke else "raw")).mkdir(exist_ok=True)
    jobs = [(tag, n, r) for tag in ("A", "B") for n in (16, 32, 64, 100) for r in range(10)]
    if args.smoke:
        jobs = [("A", 32, 0), ("B", 100, 0)]
    output = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(compute, *job, args.smoke): job for job in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            output[futures[future]] = row
            if args.smoke or index % 10 == 0 or index == len(jobs):
                print(f"EXP-5  {index}/{len(jobs)} fleets; {row['record_id']} "
                      f"{row['resources']['wall_s']:.2f}s", flush=True)
    if not args.smoke:
        combine([output[job] for job in jobs], timer)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
