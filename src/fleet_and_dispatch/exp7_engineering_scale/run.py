"""Measure public construction, informed encoding, lookup, and physical trade-offs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import ceil, log2, log10
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.benchmarks import MASTER_SEED, UNIT, boundary_family, make_depot
from common.counts import constant_log2, lower, tight
from common.io import ROOT, Timer, bit_length, read_json, require, write_csv, write_json
from common.transport import Transport, minimax
from fleet_and_dispatch.exp5b_anchored_controller.anchored import A4C, PHYSICAL_TOL, THRESHOLD_RULE, TIE_TOL, build_anchored_menu, select_anchored_code
from fleet_and_dispatch.exp5b_anchored_controller.protocol import ROLL_FIELDS, describe_roll, pack_rollout, static_rollout


OUT = ROOT / "exp7_engineering_scale"
NS = (16, 32, 50, 64, 100, 250, 500, 1000)
BITS = (1, 2, 3, 4)
PHY_METHODS = [("EDF", 0), ("LLF", 0), *[(A4C, i) for i in (1, 2, 3)]]


def ms_since(t):
    return (perf_counter_ns() - t) * 1e-6


def latency_case(n, index, small=False):
    fleet = make_depot("A", n, index)
    profiles, _ = boundary_family(fleet, "A", n, index, 3 if small else 6)
    p0 = fleet.p0 / UNIT
    c, d, e = fleet.caps / UNIT, fleet.demands / UNIT, fleet.ends
    start = perf_counter_ns()
    t = Transport(c, e, 24)
    setup = ms_since(start)
    rows = []
    for bits in BITS:
        for r, item in enumerate(profiles):
            profile = item[1][1:] / UNIT
            start = perf_counter_ns()
            table = build_anchored_menu(A4C, c, e, d, p0, bits)
            build_ms = ms_since(start)
            start = perf_counter_ns()
            residual = np.maximum(0., d - table)
            need = residual.sum(axis=-1)
            rank = t.rank_terms(residual)
            rank_ms = ms_since(start)
            start = perf_counter_ns()
            values = minimax(t.online, rank, need, np.broadcast_to(profile, (len(table), len(profile))))
            minimax_ms = ms_since(start)
            start = perf_counter_ns()
            code, _ = select_anchored_code(table, values, table[0])
            tie_ms = ms_since(start)
            reference_ms, gap = None, None
            if r == 0:
                start = perf_counter_ns()
                reference = np.array([t.direct_minimax(one, profile) for one in residual])
                true_choice, _ = select_anchored_code(table, reference, table[0])
                reference_ms = ms_since(start)
                gap = float(np.max(np.abs(reference - values), initial=0.))
                require(gap < 1e-9 and abs(values[code] - reference[true_choice]) < 1e-9,
                        ("latency solver scores disagree", n, index, bits, gap))
            loops = 2048
            start = perf_counter_ns()
            for _ in range(loops):
                decoded = table[code]
            lookup_ms = ms_since(start) / loops
            require(np.shares_memory(decoded, table), "decoder copied its table row")
            require(abs(decoded.sum() - p0) < PHYSICAL_TOL, "selected row first total")
            rows.append({"n": n, "replicate": index, "bits": bits, "target_rep": r,
                         "public_build_ms": build_ms, "rank_ms": rank_ms, "minimax_ms": minimax_ms,
                         "tie_selection_ms": tie_ms, "projected_encoder_ms": rank_ms + minimax_ms + tie_ms,
                         "sparse_highs_encoder_ms": reference_ms, "sparse_highs_max_score_gap": gap,
                         "decoder_lookup_ms": lookup_ms, "lookup_iterations": loops, "transport_setup_ms": setup,
                         "C0_kw": float(c.sum()), "menu_size": len(table), "selected_code": code})
    return rows


def latency_aggregate(samples):
    totals = []
    measures = ("public_build_ms", "rank_ms", "minimax_ms", "tie_selection_ms", "projected_encoder_ms",
                "sparse_highs_encoder_ms", "decoder_lookup_ms")
    for n in NS:
        for b in BITS:
            rows = [r for r in samples if (r["n"], r["bits"]) == (n, b)]
            x = {"n": n, "bits": b, "fleets": len({r["replicate"] for r in rows}), "samples": len(rows),
                 "full_budget_samples": sum(r["menu_size"] == 2**b for r in rows),
                 "sparse_highs_samples": sum(r["sparse_highs_encoder_ms"] is not None for r in rows),
                 "C0_mean_kw": float(np.mean([r["C0_kw"] for r in rows])),
                 "max_sparse_highs_score_gap": max(r["sparse_highs_max_score_gap"]
                                                  for r in rows if r["sparse_highs_max_score_gap"] is not None)}
            for key in measures:
                data = [r[key] for r in rows if r[key] is not None]
                for name, measure in (("mean", np.mean), ("p95", lambda a: np.quantile(a, .95)), ("max", max)):
                    x[f"{key}_{name}"] = float(measure(data))
            totals.append(x)
    return totals


def physical_large(index, smoke):
    timer = Timer()
    raw = OUT / ("smoke" if smoke else "raw")
    base = raw / f"A_n1000_r{index:02}"
    if base.with_suffix(".json").exists() and base.with_suffix(".npz").exists():
        return read_json(base.with_suffix(".json"))
    fleet = make_depot("A", 1000, index)
    profiles, _ = boundary_family(fleet, "A", 1000, index, 3 if smoke else 30)
    target = np.stack([p[1] for p in profiles]) / UNIT
    plans, notes = static_rollout(fleet.caps / UNIT, fleet.ends, fleet.demands / UNIT,
                                  target, PHY_METHODS, [MASTER_SEED, 90, index])
    np.savez_compressed(base.with_suffix(".npz"), **pack_rollout(plans, notes))
    output = {"id": base.stem, "replicate": index, "n": 1000,
              "fleet": fleet.compact(), "roll": notes, "resources": timer.read(), "failures": 0}
    write_json(base.with_suffix(".json"), output)
    return output


def physical_tables(result):
    old = read_json(ROOT / "exp5b_anchored_controller/exp5b_summary.json")
    stored = {(r["method"], r["bits"]): r for r in old["boundary_rolling"]
              if r["benchmark"] == "A" and r["n"] == 100}
    cases = []
    for r in result:
        with np.load(OUT / "raw" / f"{r['id']}.npz") as arr:
            cases.append(({k: arr[k] for k in ROLL_FIELDS}, r["roll"]))
    return [stored[k] for k in PHY_METHODS] + describe_roll(cases, PHY_METHODS, {"benchmark": "A", "n": 1000})


def translation(physics):
    rows = []
    for n in (100, 1000):
        M_lower, M_upper = lower(n), tight(n)
        b0, b1 = bit_length(M_lower), bit_length(M_upper)
        leading = n * log2(3)
        zero = {r["method"]: r for r in physics if r["n"] == n and r["bits"] == 0}
        advised = {r["bits"]: r for r in physics if r["n"] == n and r["method"] == A4C}
        baseline_kw = zero["LLF"]["mean_sub_capacity_kw"]
        cases = [
            ("Offline trajectory plus dispatch matrix", 64 * 24 * (n + 1), None, "ideal offline dispatch", None),
            ("Certified zero-tolerance first-action advice", b1, None, "one exact first action; tail extension exists", None),
            *[(f"A4C-{b}", b, advised[b], "tested finite-budget controller; report measured tracking", None)
              for b in (1, 2, 3)],
            *[(k, 0, v, "causal public-state controller", None) for k, v in zero.items()]
        ]
        for name, bits, profile, scope, extra in cases:
            rows.append({
                "n": n, "architecture": name, "C0_mean_kw": baseline_kw, "C0_mean_MW": baseline_kw / 1000,
                "target_band_2pct_C0_kw": .02 * baseline_kw, "downlink_coordination_bits_per_slot": bits,
                "downlink_payload_byte_equivalent": bits / 8, "downlink_byte_aligned_payload": ceil(bits / 8),
                "uplink_additional_coordination_bits_per_slot": 0,
                "uplink_public_state_example_bits_per_slot": 3 * 64 * n,
                "per_car_offline_matrix_bytes": 8 * n * 24 if name.startswith("Offline") else None,
                "aggregate_offline_curve_bytes": 8 * 24 if name.startswith("Offline") else None,
                "exact_advice_certified_bits_lower": b0 if name.startswith("Certified") else None,
                "exact_advice_certified_bits_upper": b1 if name.startswith("Certified") else None,
                "exact_advice_leading_term_bits": leading if name.startswith("Certified") else None,
                "exact_advice_leading_term_ceil_byte_aligned": ceil(ceil(leading) / 8) if name.startswith("Certified") else None,
                "log10_3_to_n_actions": n * log10(3) if name.startswith("Certified") else None,
                "log10_lower_menu_table_bytes": log10(M_lower) + log10(8 * n) if name.startswith("Certified") else None,
                "peak_kw_mean": profile["peak_kw_mean"] if profile else (0. if name.startswith("Offline") else None),
                "peak_kw_p95": profile["peak_kw_p95"] if profile else (0. if name.startswith("Offline") else None),
                "peak_MW_p95": profile["peak_kw_p95"] / 1000 if profile else (0. if name.startswith("Offline") else None),
                "peak_kw_max": profile["peak_kw_max"] if profile else (0. if name.startswith("Offline") else None),
                "within_2pct_online_measured": profile["within_online_2pct"] if profile else None,
                "within_2pct_sub_measured": profile["within_sub_2pct"] if profile else None,
                "tracking_scope": scope,
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    timer = Timer()
    (OUT / ("smoke" if opts.smoke else "raw")).mkdir(exist_ok=True)
    latency_clock = Timer()
    samples = []
    for n in ((100, 1000) if opts.smoke else NS):
        for i in range(1 if opts.smoke else 10):
            samples.extend(latency_case(n, i, opts.smoke))
        print(f"EXP-7 latency n={n} complete", flush=True)
    resource_latency = latency_clock.read()
    jobs = range(1 if opts.smoke else 10)
    physical_clock = Timer()
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        result = list(pool.map(physical_large, jobs, [opts.smoke] * len(jobs)))
    if opts.smoke:
        return
    physical = physical_tables(result)
    aggregate = latency_aggregate(samples)
    comms = translation(physical)
    write_csv(OUT / "engineering_latency_raw.csv", samples)
    write_csv(OUT / "engineering_latency.csv", aggregate)
    write_csv(OUT / "engineering_physical_tracking.csv", physical)
    write_csv(OUT / "engineering_translation.csv", comms)
    write_json(OUT / "engineering_translation.json", {
        "payloads": comms,
        "architecture_assumptions": "Gross coordination signals only. Shared public-state telemetry is unchanged; "
                                    "illustrative upload admits 64 bits each for c, d, and deadline per EV per slot. "
                                    "Framing, addresses, security, redundancy and physical-layer headers are outside "
                                    "the payload model. One index requires a full byte if sent byte-aligned.",
        "horizon": "24 future slots refreshed once per decision for the offline payload example.",
        "finite_bounds": "Certified ceil-log interval separated from the leading asymptotic n*log2(3).",
        "universal_const_upper_log2_at_2pct": constant_log2(__import__("fractions").Fraction(1, 50)),
    })
    write_json(OUT / "exp7_summary.json", {
        "status": "COMPLETED", "failures": 0, "seed": MASTER_SEED, "host": platform.platform(),
        "logical_cores": os.cpu_count(), "numpy": np.__version__, "threshold_rule": THRESHOLD_RULE,
        "tie_tolerance": TIE_TOL, "sizes": NS, "fleets_per_size": 10, "bit_budgets": BITS,
        "latency_samples": len(samples), "per_group_sparse_highs_crosschecks": 10,
        "projected_timing_scope": "One target with separate timings for public table, rank terms, minimax and "
                                  "tie selection. Sparse HiGHS includes per-candidate matrix assembly. "
                                  "Decoder measures index-to-row-view only, not per-EV actuator communication.",
        "physical_method_trajectories_n1000": sum(r["roll"]["full_delivery"] for r in result),
        "physical_residual_max_n1000": max(r["roll"]["max_delivery_residual"] for r in result),
        "latency": aggregate, "physical": physical, "translation": comms,
        "resources": {**timer.read(), "latency": resource_latency, "physical": physical_clock.read(),
                      "worker_cpu_s": sum(r["resources"]["process_cpu_s"] for r in result)},
    })


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
