"""Benchmark C. Observed JPL EV sessions and independent OPSD net-load shapes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from common.benchmarks import MASTER_SEED
from common.control import ROLL_METHODS, SINGLE_METHODS, rollout_static, single_step
from common.io import Timer, bit_length, digest, read_json, require, write_csv, write_json, ROOT
from common.statistics import rates
from common.transport import Transport
from fleet_and_dispatch.exp4_scaling.run import EPSILONS, greedy_menu, lower_witness, source_hits
from real_trace_replay.exp6_real_trace.inputs import CAP_KW, DATA, SOURCE_STATUS, inputs
from real_trace_replay.exp6_real_trace.window import WindowLP, dynamic_rollout


OUT = ROOT / "exp6_real_trace"
STATIC_ROLL = [m for m in SINGLE_METHODS if m[1] is not None]


def compatibility(transport, demands, p0, target, epsilon, hits, assignment):
    guaranteed = (hits.T.astype(np.int16) @ hits.astype(np.int16)) > 0
    certified = assignment[:, None] == assignment
    yes = no = direct = 0
    evidence = []
    lo, hi = transport.singleton_intervals(demands, p0, target, epsilon)
    for i, j in combinations(range(len(target)), 2):
        if certified[i, j]:
            method, result = "assigned_menu", True
        elif guaranteed[i, j]:
            method, result = "common_source_action_projection", True
        else:
            a = np.maximum(lo[i], lo[j])
            b = np.minimum(hi[i], hi[j])
            if np.any(a > b + 1e-8) or a.sum() > p0 + 1e-8 or b.sum() < p0 - 1e-8:
                method, result = "disjoint_projected_intervals", False
            else:
                method = "joint_sparse_highs"
                result = transport.joint(demands, p0, target[[i, j]], epsilon) is not None
                direct += 1
        yes += result
        no += not result
        evidence.append([i, j, result, method])
    return yes, no, direct, evidence


def static_job(index, snap, shapes):
    clock = Timer()
    name = f"snap{index:02}"
    j_path, a_path = OUT / "raw" / f"{name}.json", OUT / "raw" / f"{name}.npz"
    if j_path.exists() and a_path.exists():
        return read_json(j_path)
    caps, demands, ends, p0, meta = snap
    cap_matrix = caps[:, None] * (ends[:, None] >= np.arange(25))
    base = WindowLP(cap_matrix)
    projections = [base.project(demands, s, p0) for s in shapes]
    targets, plans, desired, cost, res = map(np.asarray, zip(*projections))
    sources = plans[:, :, 0]
    require(np.max(np.abs(targets[:, 0] - p0)) == 0., "real target first total")
    future = targets[:, 1:]
    transport = Transport(caps, ends, 24)
    rank = transport.rank_terms(np.maximum(0., demands - sources))
    menus = []
    arrays = {"caps": caps, "demands": demands, "ends": ends, "targets": targets,
              "input_shapes": shapes, "scaled_grid_references": desired, "projected_primal": plans,
              "projected_l1_change": cost, "future_lp_vehicle": transport.row,
              "future_lp_slot": transport.col + 1}
    for j, e in enumerate(EPSILONS):
        timer = Timer()
        hits = source_hits(transport, rank, demands.sum() - p0, future, e)
        a, assignment, plan, solver = greedy_menu(transport, demands, p0, future, sources, rank, e, hits)
        lower, edges = lower_witness(transport, demands, p0, future, e)
        yes, no, checker, pair_rows = compatibility(transport, demands, p0, future, e, hits, assignment)
        arrays.update({f"actions_{j}": a, f"assign_{j}": assignment, f"plans_{j}": plan,
                       f"compatibility_{j}": np.array([r[2] for r in pair_rows], dtype=bool),
                       f"compatibility_proof_{j}": np.array([r[3] for r in pair_rows])})
        menus.append({"snapshot": name, "day": meta["day"], "time": meta["local_time"],
                      "n": len(caps), "epsilon": e, "scenarios": len(targets),
                      "distinct_projected_targets": len(np.unique(targets.round(9), axis=0)),
                      "menu_upper": len(a), "menu_lower": len(lower), "advice_bits": bit_length(len(a)),
                      "packing_members": lower, "packing_candidate_edges": edges,
                      "compatible_pairs": yes, "incompatible_pairs": no, "pair_denominator": yes + no,
                      "compatibility_rate": yes / (yes + no), "pair_joint_lp_checks": checker,
                      "failures": 0, **solver, **timer.read()})
    rng = np.random.default_rng([MASTER_SEED, index, 6])
    values, codes, actions, timing, single_stats = single_step(caps, ends, demands, targets, rng)
    peak, rmse, seconds, relative, rolling_plans, rolling_stats = rollout_static(
        caps, ends, demands, targets, STATIC_ROLL, seed=MASTER_SEED + index)
    arrays.update({
        "single_errors": np.stack([values[k] for k in SINGLE_METHODS]),
        "single_codes": np.stack([codes[k] for k in SINGLE_METHODS]),
        **{f"single_actions_{i}": actions[k] for i, k in enumerate(SINGLE_METHODS) if k in actions},
        "rolling_peak": peak, "rolling_rmse": rmse, "rolling_relative": relative,
        "rolling_plans": rolling_plans,
    })
    np.savez_compressed(a_path, **arrays)
    result = {"kind": "static", "id": name, "meta": meta, "menus": menus, "scenarios": len(shapes),
              "max_projection_residual": float(res.max()), "l1_mean": float(cost.mean()),
              "l1_max": float(cost.max()), "single_validation": single_stats,
              "single_timing": [timing[k] for k in SINGLE_METHODS], "rolling_validation": rolling_stats,
              "rolling_elapsed": seconds.tolist(), "resources": clock.read(), "failures": 0}
    write_json(j_path, result)
    return result


def dynamic_job(index, case, grid_date, shape):
    clock = Timer()
    name = f"dynamic{index:02}"
    j_path, a_path = OUT / "raw" / f"{name}.json", OUT / "raw" / f"{name}.npz"
    if j_path.exists() and a_path.exists():
        return read_json(j_path)
    cap, d, meta = case
    projected, oracle, scaled, l1, residual = WindowLP(cap).project(d, shape)
    error, plans, seconds, info = dynamic_rollout(cap, d, projected, nominal=CAP_KW / 2)
    peak = error.max(axis=1)
    rmse = np.sqrt((error**2).sum(axis=1) / info["active_slots"])
    np.savez_compressed(a_path, capacity_kwh=cap, demand_kwh=d, target=projected,
                        offline_plans=oracle, measured_grid_shape=shape, scaled_grid_reference=scaled,
                        plans=plans, relative=error, peak=peak, rmse=rmse)
    rows = []
    for i, (method, bits) in enumerate(ROLL_METHODS):
        rows.append({
            "date": meta["day"], "grid_date": grid_date, "n_sessions": meta["sessions"],
            "midday_arrivals": meta["midday_arrivals"], "midday_departures": meta["midday_departures"],
            "experiment_scope": "dynamic_arrivals_outside_static_theorem", "method": method,
            "bits_per_slot": bits, "peak_error": float(peak[i]), "rmse": float(rmse[i]),
            "within_2pct": bool(peak[i] <= .02 + 1e-12), "full_delivery": True,
            "delivery_residual_kwh": info["delivery_residual"],
            "mean_step_ms": 1000 * seconds[i] / info["active_slots"], "failures": 0,
        })
    result = {"kind": "dynamic", "id": name, "meta": meta, "rows": rows, "grid_date": grid_date,
              "l1": l1, "projection_residual": residual, "validation": info, "resources": clock.read()}
    write_json(j_path, result)
    return result


def controller_table(static):
    one, peak, rmse = [], [], []
    for record in static:
        with np.load(OUT / "raw" / f"{record['id']}.npz") as archive:
            one.append(archive["single_errors"])
            peak.append(archive["rolling_peak"])
            rmse.append(archive["rolling_rmse"])
    rows, pooled = [], []
    units = ([(record["id"], [j]) for j, record in enumerate(static)]
             + [("all", list(range(len(static))))])
    for name, ids in units:
        samples = [static[j] for j in ids]
        single = np.concatenate([one[j] for j in ids], axis=1)
        rolling = np.concatenate([peak[j] for j in ids], axis=1)
        rmses = np.concatenate([rmse[j] for j in ids], axis=1)
        common = {"snapshot": name, "n": samples[0]["meta"]["n"] if len(samples) == 1 else None,
                  "snapshots": len(samples)}
        for i, (method, bits) in enumerate(SINGLE_METHODS):
            sizes = [r["single_timing"][i]["menu_size"] for r in samples]
            time = [r["single_timing"][i]["build_ms"] for r in samples]
            rows.append({**common, "protocol": "single", "method": method, "bits": bits,
                         "scenarios": single.shape[1], **rates(single[i]), "mean_trajectory_rmse": None,
                         "mean_menu_build_ms": None if bits is None else float(np.mean(time)),
                         "mean_step_ms": None,
                         "mean_effective_menu_size": None if bits is None else float(np.mean(sizes)),
                         "full_delivery": None, "failures": 0})
        ticks = sum(r["scenarios"] * r["rolling_validation"]["active_slots"] for r in samples)
        for i, (method, bits) in enumerate(STATIC_ROLL):
            rows.append({**common, "protocol": "rolling", "method": method, "bits": bits,
                         "scenarios": rolling.shape[1], **rates(rolling[i]),
                         "mean_trajectory_rmse": float(rmses[i].mean()), "mean_menu_build_ms": None,
                         "mean_step_ms": 1000 * sum(r["rolling_elapsed"][i] for r in samples) / ticks,
                         "mean_effective_menu_size": float(np.mean([r["rolling_validation"]["effective_menu_mean"][i]
                                                                   for r in samples])),
                         "full_delivery": rolling.shape[1], "failures": 0})
        if name == "all":
            pooled = [r for r in rows if r["snapshot"] == "all"]
    return rows, pooled


def finalize(static, dynamic, provenance, input_resources, timer):
    menus = [r for record in static for r in record["menus"]]
    controller, pooled = controller_table(static)
    drows = [r for record in dynamic for r in record["rows"]]
    daily = []
    for name, bits in ROLL_METHODS:
        group = [r for r in drows if (r["method"], r["bits_per_slot"]) == (name, bits)]
        daily.append({"method": name, "bits_per_slot": bits, "days": len(group),
                      **rates(np.array([r["peak_error"] for r in group])),
                      "mean_trajectory_rmse": float(np.mean([r["rmse"] for r in group])),
                      "mean_step_ms": float(np.mean([r["mean_step_ms"] for r in group])),
                      "full_delivery": len(group), "failures": 0})
    write_csv(OUT / "real_trace_menu_vs_eps.csv", [{k: v for k, v in r.items() if k != "packing_members"}
                                                 for r in menus])
    write_csv(OUT / "real_trace_controller.csv", controller)
    write_csv(OUT / "real_trace_dynamic_arrivals.csv", drows)
    all_menu_totals = [{
        "epsilon": e, "snapshots": len(static),
        "mean_menu_upper": float(np.mean([r["menu_upper"] for r in menus if r["epsilon"] == e])),
        "mean_advice_bits": float(np.mean([r["advice_bits"] for r in menus if r["epsilon"] == e])),
        "mean_compatibility_rate": float(np.mean([r["compatibility_rate"] for r in menus if r["epsilon"] == e])),
        "profiles": sum(r["scenarios"] for r in menus if r["epsilon"] == e),
    } for e in EPSILONS]
    provenance_path = DATA / "data_provenance.json"
    summary = {"status": "COMPLETED", "data_provenance_sha256": digest(provenance_path),
               "data_origins": provenance["sources"], "snapshots": len(static),
               "static_scenarios": sum(x["scenarios"] for x in static),
               "static_pair_decisions": sum(r["pair_denominator"] for r in menus),
               "transport_lp_checks": sum(r["lp_checks"] for r in menus),
               "pair_joint_lp_checks": sum(r["pair_joint_lp_checks"] for r in menus),
               "static_single_method_scenarios": len(SINGLE_METHODS) * sum(x["scenarios"] for x in static),
               "static_rolling_full_delivery": sum(x["rolling_validation"]["full_delivery_trajectories"] for x in static),
               "dynamic_days": len(dynamic), "dynamic_method_days": len(drows),
               "dynamic_session_instances": sum(x["meta"]["sessions"] for x in dynamic),
               "dynamic_midday_arrivals": sum(x["meta"]["midday_arrivals"] for x in dynamic),
               "dynamic_midday_departures": sum(x["meta"]["midday_departures"] for x in dynamic),
               "dynamic_lp_checks": sum(x["validation"]["minimax_lp_checks"] for x in dynamic),
               "dynamic_clipped_sessions": provenance["dynamic_clipped_sessions"],
               "dynamic_clipped_kwh": provenance["dynamic_clipped_energy_kwh"],
               "max_dynamic_delivery_residual_kwh": max(x["validation"]["delivery_residual"] for x in dynamic),
               "max_static_delivery_residual_kwh": max(x["rolling_validation"]["max_delivery_residual"] for x in static),
               "max_static_projection_residual_kwh": max(x["max_projection_residual"] for x in static),
               "max_static_transport_residual_kwh": max(r["max_primal_residual"] for r in menus),
               "failures": 0,
               "resources": {**timer.read(), "input_processing": input_resources,
                             "worker_cpu_s": sum(x["resources"]["process_cpu_s"] for x in static + dynamic),
                             "worker_wall_s_sum": sum(x["resources"]["wall_s"] for x in static + dynamic)},
               "menu": all_menu_totals, "controller": pooled, "dynamic_rollout": daily}
    write_json(OUT / "real_trace_summary.json", summary)
    write_json(OUT / "STATUS.json", {"STATUS": "COMPLETED", "data_provenance": "data/data_provenance.json",
                                    "sha256": summary["data_provenance_sha256"],
                                    "snapshot_scenarios": summary["static_scenarios"], "dynamic_days": len(dynamic)})


def dry_run():
    capacity = np.array([[1., 1., 0.], [0., 1., 1.]])
    demand = np.array([1.5, 1.5])
    target, primal, _, _, _ = WindowLP(capacity).project(demand, np.array([.1, 3.0, .2]))
    errors, plans, _, info = dynamic_rollout(capacity, demand, target, 1.)
    require(np.max(np.abs(primal.sum(axis=1) - demand)) < 1e-9 and info["delivery_residual"] < 1e-9
            and np.all(plans <= capacity) and len(errors) == len(ROLL_METHODS),
            "dynamic dry-run verification")
    print("PASS synthetic in-memory dry-run (unit test only; not part of Benchmark C).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        dry_run()
        return
    timer = Timer()
    if not list((DATA / "acn_jpl").glob("*.receipt.json")) or not (DATA / "opsd_receipt.json").is_file():
        write_json(OUT / "STATUS.json", {
            "STATUS": "DATA_REQUIRED", "sources": SOURCE_STATUS,
            "acquisition": "python src/real_trace_replay/exp6_real_trace/download.py",
            "expected_files": {"acn_jpl/*_page*.json.gz": ["sessionID", "stationID", "connectionTime",
                               "disconnectTime", "kWhDelivered", "chargingCurrent.timestamps",
                               "chargingCurrent.current", "pilotSignal"],
                               "opsd_time_series_15min.csv": ["utc_timestamp", *[
                                   "DE_load_actual_entsoe_transparency",
                                   "DE_wind_generation_actual", "DE_solar_generation_actual"]]},
        })
        raise SystemExit("Measured input files are required. See data_provenance/DATA_PROVENANCE.md.")
    snapshot_count, day_count = (1, 1) if args.smoke else (30, 20)
    snap, day, grid, provenance = inputs(snapshot_count, day_count)
    input_resources = timer.read()
    print(f"EXP-6  {len(snap)} JPL snapshots, {len(day)} real dynamic days and {len(grid)} grid workdays",
          flush=True)
    (OUT / "raw").mkdir(exist_ok=True)
    if args.smoke:
        dry_run()
        return
    write_json(OUT / "grid_shape_dates.json", [x[0].isoformat() for x in grid])
    static, dynamic = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for i, item in enumerate(snap):
            time_index = item[-1]["grid_start"]
            shapes = np.stack([x[1][time_index:time_index + 25] for x in grid])
            futures[pool.submit(static_job, i, item, shapes)] = ("static", i)
        for i, item in enumerate(day):
            stamp, grid_profile = grid[i]
            futures[pool.submit(dynamic_job, i, item, str(stamp), grid_profile[14:42])] = ("dynamic", i)
        for j, future in enumerate(as_completed(futures), 1):
            phase, i = futures[future]
            result = future.result()
            (static if phase == "static" else dynamic)[i] = result
            if j % 5 == 0 or j == len(futures):
                print(f"EXP-6  {j}/{len(futures)} {result['id']}, {result['resources']['wall_s']:.2f}s",
                      flush=True)
    finalize([static[i] for i in range(len(snap))], [dynamic[i] for i in range(len(day))],
             provenance, input_resources, timer)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
