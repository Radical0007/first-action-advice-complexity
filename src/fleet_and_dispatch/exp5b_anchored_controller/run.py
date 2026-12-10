"""Paired A/B reruns, measured-grid rollouts, and synthetic ordering challenges."""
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

from common.benchmarks import MASTER_SEED, UNIT, boundary_family, make_depot
from common.io import ROOT, Timer, read_json, require, write_csv, write_json
from real_trace_replay.exp6_real_trace.inputs import grid_days
from real_trace_replay.exp6_real_trace.window import WindowLP

from fleet_and_dispatch.exp5b_anchored_controller.anchored import A4C, ALL_EDF, ALL_LDF, THRESHOLD_RULE, TIE_TOL
from fleet_and_dispatch.exp5b_anchored_controller.bench_d import TAGS, boundary_d, make_d
from fleet_and_dispatch.exp5b_anchored_controller.protocol import (D_METHODS, ROLL, ROLL_FIELDS, SINGLE, describe_one,
                                                describe_roll, pack_rollout, single, static_rollout)


OUT = ROOT / "exp5b_anchored_controller"


def spawn_tasks():
    first = [(tag, n, i) for tag in ("A", "B") for n in (16, 32, 64, 100) for i in range(10)]
    challenge = [(tag, n, i) for tag in TAGS for n in (32, 64) for i in range(15)]
    # Launch the most expensive paired replays first.
    return sorted(first, key=lambda x: (x[1] not in (32, 100), -x[1], x[2], x[0])) + challenge


def observed_smooth_shapes():
    receipt = read_json(ROOT / "data/opsd_receipt.json")
    shapes, _ = grid_days(ROOT / "data" / receipt["file"], receipt["raw_rows"])
    keep = shapes[::2]
    return np.stack([shape[18:43] for day, shape in keep]), [str(day) for day, _ in keep]


def compute(tag, n, replica, shapes, smoke, fresh=False):
    timer = Timer()
    raw = OUT / ("smoke" if smoke else "raw")
    ident = f"{tag}_n{n}_r{replica:02}"
    path = raw / f"{ident}.json"
    arrays_file = raw / f"{ident}.npz"
    if not fresh and path.is_file() and arrays_file.is_file():
        cached = read_json(path)
        if "boundary_generation" in cached:
            return cached
    challenge = tag in TAGS
    proof = {}
    if challenge:
        fleet, proof = make_d(tag, n, replica)
        generated, info = boundary_d(tag, n, replica, fleet)
        methods = D_METHODS
    else:
        fleet = make_depot(tag, n, replica)
        generated, info = boundary_family(fleet, tag, n, replica, 50)
        methods = SINGLE
    units = np.stack([x[1] for x in generated])
    offline_first = np.stack([x[2] for x in generated])
    if not challenge:
        reference_json = read_json(ROOT / f"exp5_controller/raw/{ident}.json")
        require(fleet.compact() == reference_json["fleet"], "paired fleet state changed")
        with np.load(ROOT / f"exp5_controller/raw/{ident}.npz") as old:
            require(np.array_equal(old["profile_units"], units)
                    and np.array_equal(old["source_first_units"], offline_first)
                    and np.array_equal(old["weights"], np.stack([x[3] for x in generated])),
                    "paired reference differs")
        proof["round1_exact_input_match"] = True
    c, e, d = fleet.caps / UNIT, fleet.ends, fleet.demands / UNIT
    target = units / UNIT
    seed = [MASTER_SEED, n, replica, 75, (list(TAGS) + ["A", "B"]).index(tag)]
    if smoke:
        target = target[:6]
    linear, single_meta = single(c, e, d, target, methods, seed)
    arrays = {"single_errors": linear["errors"], "single_codes": linear["codes"], "targets": target,
              "offline_first_units": offline_first[:len(target)],
              "boundary_weights": np.stack([x[3] for x in generated[:len(target)]])}
    record = {
        "id": ident, "benchmark": tag, "n": n, "replicate": replica, "fleet": fleet.compact(),
        "proof": proof, "boundary_generation": info, "single": single_meta,
        "scenarios": len(target), "failures": 0,
    }
    for label in ("boundary", "smooth"):
        if challenge or n not in (32, 100) or (label == "smooth" and tag != "A"):
            continue
        if label == "smooth":
            wl = WindowLP(c[:, None] * (e[:, None] >= np.arange(25)))
            values = [wl.project(d, shape, fleet.p0 / UNIT) for shape in shapes[:(3 if smoke else 30)]]
            goals = np.stack([p[0] for p in values])
            arrays["smooth_oracle_plans"] = np.stack([p[1] for p in values])
        else:
            goals = target[:(3 if smoke else 30)]
        raw_roll, note = static_rollout(c, e, d, goals, ROLL, seed)
        arrays.update({f"{label}_{k}": v for k, v in pack_rollout(raw_roll, note).items()})
        record[label] = note
    np.savez_compressed(arrays_file, **arrays)
    record["resources"] = timer.read()
    write_json(path, record)
    return record


def pairing_report(cases, methods, key, rows):
    names = [("4Class-Pure", "All-EDF-Pure", "All-LDF-Pure"), (A4C, ALL_EDF, ALL_LDF)]
    errors = np.concatenate([a["errors"] for a, _ in cases], axis=1)
    lookup = {k: i for i, k in enumerate(methods)}
    for main, edf, ldf in names:
        for bits in (1, 2, 3):
            x = errors[lookup[main, bits]]
            for contrast in (edf, ldf):
                y = errors[lookup[contrast, bits]]
                rows.append({**key, "menu": main, "ablation": contrast, "bits": bits,
                             "scenarios": len(x), "wins": int(np.count_nonzero(x < y - 1e-12)),
                             "ties": int(np.count_nonzero(np.abs(x - y) <= 1e-12)),
                             "losses": int(np.count_nonzero(x > y + 1e-12)),
                             "mean_advantage": float(np.mean(y - x)),
                             "p95_advantage": float(np.quantile(y, .95) - np.quantile(x, .95))})


def combine(results, run_time, dates):
    groups = {}
    for record in results:
        groups.setdefault((record["benchmark"], record["n"]), []).append(record)
    single_rows, rolling, smooth, challenge, contrasts = [], [], [], [], []
    for (tag, n), reports in sorted(groups.items()):
        key = {"benchmark": tag, "n": n}
        cases, rolls, smooth_cases = [], [], []
        for row in reports:
            with np.load(OUT / "raw" / f"{row['id']}.npz") as arr:
                cases.append(({"errors": arr["single_errors"], "codes": arr["single_codes"]}, row["single"]))
                if "boundary" in row:
                    rolls.append(({k: arr[f"boundary_{k}"] for k in ROLL_FIELDS}, row["boundary"]))
                if "smooth" in row:
                    smooth_cases.append(({k: arr[f"smooth_{k}"] for k in ROLL_FIELDS}, row["smooth"]))
        if tag in TAGS:
            challenge.extend(describe_one(cases, D_METHODS, key))
            pairing_report(cases, D_METHODS, key, contrasts)
        else:
            single_rows.extend(describe_one(cases, SINGLE, key))
        if rolls:
            rolling.extend(describe_roll(rolls, ROLL, key))
        if smooth_cases:
            smooth.extend(describe_roll(smooth_cases, ROLL, key))
    for name, rows in (("anchored_single_step", single_rows), ("anchored_rolling", rolling),
                       ("anchored_rolling_smooth", smooth), ("benchmark_d_ordering_ablation", challenge),
                       ("benchmark_d_paired_ordering", contrasts)):
        write_csv(OUT / f"{name}.csv", rows)
    proofs = [x for x in results if x["benchmark"] in TAGS]
    payload = {
        "status": "COMPLETED", "seed": MASTER_SEED, "threshold_rule": THRESHOLD_RULE,
        "tie_tolerance": TIE_TOL, "failures": 0, "nominal_match_fleets": len(results) - len(proofs),
        "benchmark_d_fleets": len(proofs),
        "paired_ab_single_scenarios": sum(x["scenarios"] for x in results if x["benchmark"] not in TAGS),
        "benchmark_d_scenarios": sum(x["scenarios"] for x in proofs),
        "benchmark_d_group_means": {tag: {
             k: float(np.mean([r["proof"][k] for r in proofs if r["benchmark"] == tag]))
             for k in ("challenge_h", "challenge_l", "public_K", "mean_utilization")} for tag in TAGS},
        "single_slot_anchor_comparisons": sum(x["single"]["anchor_comparisons"] for x in results),
        "max_single_slot_deficit_over_llf": max(x["single"]["anchor_max_deficit"] for x in results),
        "single_minimax_crosschecks": sum(x["single"]["minimax_crosschecks"] for x in results),
        "max_single_minimax_lp_gap": max(x["single"]["max_minimax_gap"] for x in results),
        "rolled_boundary_method_trajectories": sum(x["boundary"]["full_delivery"] for x in results if "boundary" in x),
        "rolled_smooth_method_trajectories": sum(x["smooth"]["full_delivery"] for x in results if "smooth" in x),
        "max_delivery_residual": max(x[k]["max_delivery_residual"] for x in results
                                    for k in ("boundary", "smooth") if k in x),
        "max_physics_residual": max(x[k]["max_physical_residual"] for x in results
                                   for k in ("boundary", "smooth") if k in x),
        "smooth_OPSD_dates": dates, "single_methods": SINGLE, "rolling_methods": ROLL, "d_methods": D_METHODS,
        "single_step": single_rows, "boundary_rolling": rolling, "smooth_rolling": smooth,
        "d_ordering": challenge, "d_paired_contrasts": contrasts,
        "resources": {**run_time.read(), "worker_cpu_s": sum(x["resources"]["process_cpu_s"] for x in results),
                      "worker_wall_s_sum": sum(x["resources"]["wall_s"] for x in results)},
    }
    write_json(OUT / "exp5b_summary.json", payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    opts = parser.parse_args()
    timer = Timer()
    (OUT / ("smoke" if opts.smoke else "raw")).mkdir(exist_ok=True)
    shapes, dates = observed_smooth_shapes()
    cases = spawn_tasks() if not opts.smoke else [("A", 32, 0), ("B", 100, 0), ("D-LH", 64, 0)]
    result = {}
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        futures = {pool.submit(compute, *job, shapes, opts.smoke, opts.fresh): job for job in cases}
        for j, job in enumerate(as_completed(futures), 1):
            row = job.result()
            result[futures[job]] = row
            if opts.smoke or j % 10 == 0 or j == len(cases):
                print(f"EXP-5B {j}/{len(cases)} {row['id']} {row['resources']['wall_s']:.2f}s", flush=True)
    if not opts.smoke:
        combine([result[job] for job in cases], timer, dates)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
