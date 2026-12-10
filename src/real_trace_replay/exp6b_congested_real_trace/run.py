"""Replay the accepted JPL/OPSD traces and physically bounded stress counterfactuals."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import re
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy import sparse

from common.benchmarks import MASTER_SEED, WEIGHT_FAMILIES, weights
from common.io import ROOT, Timer, bit_length, digest, read_json, require, write_csv, write_json
from common.transport import Transport, solve
from fleet_and_dispatch.exp4_scaling.run import EPSILONS, greedy_menu, lower_witness
from fleet_and_dispatch.exp5b_anchored_controller.protocol import (REAL_ROLL, REAL_SINGLE, ROLL_FIELDS, describe_one,
                                                describe_roll, dynamic_rollout, pack_rollout, single,
                                                static_rollout)
from real_trace_replay.exp6_real_trace.inputs import CAP_KW
from real_trace_replay.exp6_real_trace.window import WindowLP


OUT = ROOT / "exp6b_congested_real_trace"
SOURCE = ROOT / "exp6_real_trace/raw"
NOMINAL = "Nominal"
STRESS = ("Stress-2.5x", "Stress-Derate50")
REGIMES = (NOMINAL, *STRESS)
DT = .5


def stress_factors(regime):
    return {NOMINAL: (1., 1.), STRESS[0]: (2.5, 1.), STRESS[1]: (1., .5)}[regime]


def transformed(demand, available, regime):
    factor, derating = stress_factors(regime)
    ask = factor * demand
    limit = .95 * available * derating
    d = ask if regime == NOMINAL else np.minimum(ask, limit)
    clips = ask - d
    return d, {"energy_scale": factor, "power_derating": derating, "clipped_sessions": int((clips > 1e-10).sum()),
               "clipped_energy_kwh": float(clips.sum()), "measured_session_kwh": float(demand.sum()),
               "requested_stress_kwh": float(ask.sum()), "retained_demand_kwh": float(d.sum()),
               "rated_available_kwh": float(available.sum() * derating),
               "utilization": float(d.sum() / (available.sum() * derating))}


def project_starts(caps, ends, d, old_demand, p0):
    lo = np.maximum(0., d - ends * caps).sum()
    hi = np.minimum(caps, d).sum()
    request = p0 * d.sum() / old_demand.sum()
    return float(np.clip(request, lo, hi)), float(request)


def boundary(fleet_lp, d, total, seed, count):
    objective_rows = sparse.vstack((fleet_lp.rows, fleet_lp.cols[0]), format="csr")
    rhs = np.r_[d, total]
    sets, targets, plans, objective = set(), [], [], []
    rng = np.random.default_rng(seed)
    for k in range(count):
        family = WEIGHT_FAMILIES[k % len(WEIGHT_FAMILIES)]
        for retry in range(1500):
            w = weights(rng, fleet_lp.slots - 1, family, retry)
            w = np.r_[0., w]
            result = solve(-w[fleet_lp.col], bounds=fleet_lp.bounds, A_eq=objective_rows, b_eq=rhs)
            require(result.success, ("JPL boundary LP", result.message))
            x = result.x
            p = fleet_lp.cols @ x
            residual = max(np.max(np.abs(objective_rows @ x - rhs), initial=0.),
                           np.max(x - fleet_lp.maxima, initial=0.), np.max(-x, initial=0.))
            require(residual < 1e-9, ("JPL boundary primal residual", residual))
            p[0] = total
            key = p.round(9).tobytes()
            if key in sets:
                continue
            sets.add(key)
            targets.append(p)
            plan = np.zeros_like(fleet_lp.capacities)
            plan[fleet_lp.row, fleet_lp.col] = x
            plans.append(plan)
            objective.append(w)
            break
        else:
            raise ArithmeticError("could not expose 60 distinct stress-case boundary profiles")
    return np.stack(targets), np.stack(plans), np.stack(objective)


def menu_sweep(c, e, d, profiles, stored_primal):
    transport = Transport(c, e, profiles.shape[1] - 1)
    rank = transport.rank_terms(np.maximum(0., d - stored_primal[:, :, 0]))
    first = stored_primal[:, :, 0]
    targets = profiles[:, 1:]
    p0 = float(profiles[0, 0])
    arrays = {"menu_row": transport.row, "menu_time": transport.col + 1}
    rows = []
    for j, e in enumerate(EPSILONS):
        a, owner, primal, resources = greedy_menu(transport, d, p0, targets, first, rank, e)
        clique, n_edges = lower_witness(transport, d, p0, targets, e)
        require(len(clique) <= len(a), "real stress incompatible packing exceeds menu")
        rows.append({"epsilon": e, "menu_upper": len(a), "advice_bits": bit_length(len(a)),
                     "menu_lower": len(clique), "packing_members": clique, "incompatible_edges_bound": n_edges,
                     "profiles": len(targets), **resources})
        arrays.update({f"menu_{j}_actions": a, f"menu_{j}_owners": owner, f"menu_{j}_plans": primal})
    return rows, arrays


def output_paths(ident, smoke):
    directory = OUT / ("smoke" if smoke else "raw")
    return directory / f"{ident}.json", directory / f"{ident}.npz"


def static_job(index, regime, shape, smoke):
    timer = Timer()
    ref = f"snap{index:02}"
    ident = f"{ref}_{regime}_{shape}"
    path, archive = output_paths(ident, smoke)
    if path.exists() and archive.exists():
        return read_json(path)
    old_meta = read_json(SOURCE / f"{ref}.json")["meta"]
    length = 5 if smoke else 60
    with np.load(SOURCE / f"{ref}.npz") as old:
        c0, e, d0 = old["caps"], old["ends"], old["demands"]
        targets_old = old["targets"][:length]
        shapes = old["input_shapes"][:length]
        original_plan = old["projected_primal"][:length] if regime == NOMINAL else None
    d, transform = transformed(d0, (e + 1) * c0, regime)
    c = c0 * transform["power_derating"]
    c0_target = float(targets_old[0, 0])
    seed = [MASTER_SEED, 81, index, REGIMES.index(regime)]
    if regime == NOMINAL:
        profiles, witness = targets_old, original_plan
        first = request = c0_target
        powers = shapes
        menu_rows, menu_arrays = [], {}
    else:
        first, request = project_starts(c, e, d, d0, c0_target)
        lp = WindowLP(c[:, None] * (e[:, None] >= np.arange(25)))
        if shape == "OPSD":
            results = [lp.project(d, daily, first) for daily in shapes]
            profiles = np.stack([r[0] for r in results])
            witness = np.stack([r[1] for r in results])
            powers = shapes
        else:
            profiles, witness, powers = boundary(lp, d, first, seed, length)
        menu_rows, menu_arrays = menu_sweep(c, e, d, profiles, witness)
    gap = float(max(np.max(np.abs(witness.sum(axis=2) - d), initial=0.),
                    np.max(np.abs(witness.sum(axis=1) - profiles), initial=0.)))
    require(gap < 1e-9 and np.all(profiles[:, 0] == first), "real replay oracle primal")
    vals, one = single(c, e, d, profiles, REAL_SINGLE, seed)
    rollout, roll = static_rollout(c, e, d, profiles, REAL_ROLL, seed, slot_hours=DT)
    arrays = {"errors": vals["errors"], "single_codes": vals["codes"], "offline": witness, "shape": powers,
              "ends": e, "caps": c, **pack_rollout(rollout, roll), **menu_arrays}
    np.savez_compressed(archive, **arrays)
    value = {"id": ident, "source_id": ref, "kind": "static", "regime": regime, "shape": shape,
             "date": old_meta["day"], "n": len(c), "requested_p0_kwh": request, "implemented_p0_kwh": first,
             "projected_initial_total": abs(request - first) > 1e-10,
             "transform": transform, "oracle_residual": gap, "menus": menu_rows,
             "roll": roll, "single": one, "resources": timer.read(), "failures": 0}
    write_json(path, value)
    return value


def installed_connector_count():
    hardware = ROOT / "data/jpl_acn_hardware_source.py"
    ids = set(re.findall(r'"(AG-\dF\d+)"', hardware.read_text(encoding="utf-8")))
    require(len(ids) == 52, ("JPL reference hardware connector count", len(ids)))
    return len(ids)


def dynamic_job(index, regime, smoke):
    timer = Timer()
    ref = f"dynamic{index:02}"
    ident = f"{ref}_{regime}"
    path, archive = output_paths(ident, smoke)
    if path.exists() and archive.exists():
        return read_json(path)
    source = read_json(SOURCE / f"{ref}.json")
    with np.load(SOURCE / f"{ref}.npz") as old:
        cap0, d0, metered_shape = old["capacity_kwh"], old["demand_kwh"], old["measured_grid_shape"]
        target0, oracle0 = old["target"], old["offline_plans"]
    d, transform = transformed(d0, cap0.sum(axis=1), regime)
    cap = cap0 * transform["power_derating"]
    if regime == NOMINAL:
        target, oracle = target0, oracle0
        residual = source["projection_residual"]
    else:
        target, oracle, _, _, residual = WindowLP(cap).project(d, metered_shape)
    site = installed_connector_count() * CAP_KW * transform["power_derating"]
    rated = np.full(len(d), CAP_KW * DT * transform["power_derating"])
    rollout, meta = dynamic_rollout(cap, d, target, rated, REAL_ROLL, site, WindowLP)
    np.savez_compressed(archive, offline=oracle, inputs=metered_shape, rated=rated,
                        **pack_rollout(rollout, meta))
    value = {"id": ident, "source_id": ref, "kind": "dynamic", "date": source["meta"]["day"],
             "regime": regime, "shape": "OPSD", "n": len(d),
             "midday_arrivals": source["meta"]["midday_arrivals"],
             "midday_departures": source["meta"]["midday_departures"],
             "grid_date": source["grid_date"], "transform": transform, "roll": meta,
             "oracle_residual": residual, "resources": timer.read(), "failures": 0}
    write_json(path, value)
    return value


def write_mixed(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(path, [{k: row.get(k) for k in fields} for row in rows])


def summarize(groups):
    result, by_day = [], []
    for (kind, regime, shape), records in sorted(groups.items()):
        case = {"protocol": kind, "regime": regime, "target_family": shape}
        singles, rolls = [], []
        for row in records:
            with np.load(OUT / "raw" / f"{row['id']}.npz") as arr:
                roll = ({k: arr[k] for k in ROLL_FIELDS}, row["roll"])
                rolls.append(roll)
                if kind == "dynamic":
                    for daily in describe_roll([roll], REAL_ROLL, {**case, "day": row["date"],
                                                "grid_day": row["grid_date"], "sessions": row["n"],
                                                "midday_arrivals": row["midday_arrivals"],
                                                "clipped_sessions": row["transform"]["clipped_sessions"]}):
                        by_day.append(daily)
                else:
                    singles.append(({"errors": arr["errors"], "codes": arr["single_codes"]}, row["single"]))
        result.extend(describe_roll(rolls, REAL_ROLL, {**case, "protocol": f"{kind}_rolling"}))
        if singles:
            result.extend(describe_one(singles, REAL_SINGLE, {**case, "protocol": "static_single"}))
    return result, by_day


def menus_all(results):
    columns = []
    with (ROOT / "exp6_real_trace/real_trace_menu_vs_eps.csv").open(encoding="utf-8", newline="") as fp:
        for old in csv.DictReader(fp):
            columns.append({"regime": NOMINAL, "target_family": "OPSD", "snapshot": old["snapshot"], "n": int(old["n"]),
                            "epsilon": float(old["epsilon"]), "menu_upper": int(old["menu_upper"]),
                            "advice_bits": int(old["advice_bits"]), "menu_lower": int(old["menu_lower"]),
                            "profiles": int(old["scenarios"]), "transport_lp_checks": int(old["lp_checks"]),
                            "physical_residual": float(old["max_primal_residual"]),
                            "source": "round1_verified"})
    for case in results:
        for row in case.get("menus", []):
            columns.append({"regime": case["regime"], "target_family": case["shape"], "snapshot": case["source_id"],
                            "n": case["n"], **{k: row[k] for k in (
                                "epsilon", "menu_upper", "advice_bits", "menu_lower", "profiles")},
                            "transport_lp_checks": row["lp_checks"], "physical_residual": row["max_primal_residual"],
                            "source": "round2_verified"})
    grouped = {}
    for row in columns:
        grouped.setdefault((row["regime"], row["target_family"], row["epsilon"]), []).append(row)
    aggregates = []
    for (regime, shape, eps), members in sorted(grouped.items()):
        aggregates.append({"regime": regime, "target_family": shape, "epsilon": eps, "snapshots": len(members),
                           "mean_menu_upper": float(np.mean([r["menu_upper"] for r in members])),
                           "p95_menu_upper": float(np.quantile([r["menu_upper"] for r in members], .95)),
                           "mean_menu_lower": float(np.mean([r["menu_lower"] for r in members])),
                           "mean_advice_bits": float(np.mean([r["advice_bits"] for r in members])),
                           "one_action_snapshots": sum(r["menu_upper"] == 1 for r in members),
                           "verified_assigned_profiles": sum(r["profiles"] for r in members)})
    return columns, aggregates


def combine(results, timer):
    groups = {}
    for value in results:
        groups.setdefault((value["kind"], value["regime"], value["shape"]), []).append(value)
    controllers, by_day = summarize(groups)
    menus, menu_rollup = menus_all(results)
    write_mixed(OUT / "real_nominal_anchored.csv", [r for r in controllers if r["regime"] == NOMINAL])
    write_csv(OUT / "real_congested_menu_vs_eps.csv", menus)
    write_mixed(OUT / "real_congested_controller.csv", [r for r in controllers
                                                      if r["regime"] != NOMINAL and r["protocol"] != "dynamic_rolling"])
    write_csv(OUT / "real_congested_dynamic.csv", by_day)
    utilization = []
    for (kind, regime), members in _state_groups(results).items():
        util = [x["transform"] for x in members]
        utilization.append({"kind": kind, "regime": regime, "states": len(members),
                            "sessions": sum(r["n"] for r in members),
                            "clipped_sessions": sum(r["clipped_sessions"] for r in util),
                            "clipped_energy_kwh": sum(r["clipped_energy_kwh"] for r in util),
                            "mean_utilization": float(np.mean([r["utilization"] for r in util])),
                            "utilization_weighted_by_capacity": sum(r["retained_demand_kwh"] for r in util) /
                                                                sum(r["rated_available_kwh"] for r in util),
                            "projected_first_totals": sum(m.get("projected_initial_total", False) for m in members)})
    write_csv(OUT / "regime_utilization.csv", utilization)
    write_json(OUT / "exp6b_summary.json", {
        "status": "COMPLETED", "failures": 0,
        "source_provenance_sha256": digest(ROOT / "data/data_provenance.json"),
        "network_downloads": 0, "nominal_snapshots": 30, "nominal_dynamic_days": 20,
        "static_cases": sum(x["kind"] == "static" for x in results),
        "static_profiles": sum(x["roll"]["target_count"] for x in results if x["kind"] == "static"),
        "full_delivery_static_method_trajectories": sum(x["roll"]["full_delivery"] for x in results if x["kind"] == "static"),
        "full_delivery_dynamic_method_days": sum(x["roll"]["full_delivery"] for x in results if x["kind"] == "dynamic"),
        "max_delivery_residual_kwh": max(x["roll"]["max_delivery_residual"] for x in results),
        "max_current_residual_kwh": max(x["roll"]["max_current_residual"] for x in results),
        "pointwise_anchors": sum(x["single"]["anchor_comparisons"] for x in results if x["kind"] == "static"),
        "max_single_deficit_over_llf": max(x["single"]["anchor_max_deficit"] for x in results if x["kind"] == "static"),
        "minimax_crosschecks": sum(x["single"]["minimax_crosschecks"] for x in results if x["kind"] == "static"),
        "max_single_minimax_lp_gap": max(x["single"]["max_minimax_gap"] for x in results if x["kind"] == "static"),
        "new_transport_primal_checks": sum(r["transport_lp_checks"] for r in menus if r["source"] == "round2_verified"),
        "counterfactual_rule": "2.5x measured energy at original rated cap, or measured energy at half rated cap; "
                               "both truncated to 95% of each available window, including dynamic partial slots.",
        "nominal_first_target": "Identical stored round-1 target and primal per scenario",
        "stress_first_target": "Scale nominal first aggregate by retained demand ratio and clamp to public interval.",
        "static_capacity_denominator": "Sum of all initial online port ratings (after the regime derating).",
        "dynamic_capacity_denominator": "52 rated ports times regime-specific kW; opening C0 also recorded separately.",
        "dynamic_encoder": "Tail LP includes replayed future arrivals; public decoder uses only active vehicles.",
        "static_methods": REAL_ROLL, "utilization": utilization, "menu": menu_rollup, "controllers": controllers,
        "resources": {**timer.read(), "worker_cpu_s": sum(x["resources"]["process_cpu_s"] for x in results),
                      "worker_wall_s_sum": sum(x["resources"]["wall_s"] for x in results)},
    })


def _state_groups(records):
    groups = {}
    for r in records:
        if r["shape"] == "OPSD":
            groups.setdefault((r["kind"], r["regime"]), []).append(r)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    timer = Timer()
    (OUT / ("smoke" if opts.smoke else "raw")).mkdir(exist_ok=True)
    source = read_json(ROOT / "exp6_real_trace/STATUS.json")
    require(source["STATUS"] == "COMPLETED" and source["sha256"] == digest(ROOT / "data/data_provenance.json"),
            "round-1 real trace provenance mismatch")
    connector_count = installed_connector_count()
    static_jobs = [(i, regime, shape) for i in range(1 if opts.smoke else 30)
                   for regime in REGIMES for shape in (["OPSD"] if regime == NOMINAL else ["OPSD", "Boundary"])]
    dynamic_jobs = [(i, regime) for i in range(1 if opts.smoke else 20) for regime in REGIMES]
    keys = [(static_job, j) for j in static_jobs] + [(dynamic_job, j) for j in dynamic_jobs]
    print(f"EXP-6B using the accepted JPL and OPSD archive; nominal installation {connector_count} ports.",
          flush=True)
    result = {}
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        futures = {pool.submit(fn, *args, opts.smoke): (fn, args) for fn, args in keys}
        for i, v in enumerate(as_completed(futures), 1):
            r = v.result()
            result[futures[v]] = r
            if opts.smoke or i % 10 == 0 or i == len(keys):
                print(f"EXP-6B {i}/{len(keys)} {r['id']} {r['resources']['wall_s']:.2f}s", flush=True)
    if not opts.smoke:
        combine([result[key] for key in keys], timer)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
