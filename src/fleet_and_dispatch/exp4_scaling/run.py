"""Full factorial fleet scaling, with per-fleet restartable primal evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.benchmarks import HORIZON, MASTER_SEED, UNIT, boundary_family, make_depot
from common.io import Timer, bit_length, read_json, require, write_csv, write_json, ROOT
from common.packing import greedy_packing
from common.transport import Transport, band_violation


OUT = ROOT / "exp4_scaling"
EPSILONS = (0., .005, .01, .02, .03, .05)
SIZES = (4, 8, 16, 32, 64, 100)
COUNTS = {"A": 20, "B": 10}


def job_list():
    return (
        [(f"scale_{tag}_n{n}_r{r:02}", "scaling", tag, n, r, None, None)
         for tag, count in COUNTS.items() for n in SIZES for r in range(count)] +
        [(f"ratio_{ratio:02}_r{r:02}", "heterogeneity", "A", 32, r, ratio, None)
         for ratio in (1, 5, 20, 50) for r in range(20)] +
        [(f"urgency_{level}_r{r:02}", "urgency", "A", 32, r, None, level)
         for level in ("relaxed", "mixed", "tight") for r in range(20)]
    )


def source_hits(transport, rank, energy, targets, epsilon):
    hits = []
    size = len(targets)
    for start in range(0, size, 12):
        batch = rank[start:start + 12]
        length = len(batch)
        violation = band_violation(transport.online, np.repeat(batch, size, axis=0),
                                   np.full(length * size, energy), np.tile(targets, (length, 1)),
                                   epsilon)
        hits.append(violation.reshape(length, size) <= 2e-10)
    eligible = np.concatenate(hits)
    np.fill_diagonal(eligible, True)
    return eligible


def greedy_menu(transport, demands, p0, targets, sources, rank, epsilon, hits=None):
    residual_energy = float(demands.sum() - p0)
    if hits is None:
        hits = source_hits(transport, rank, residual_energy, targets, epsilon)
    assignment = np.full(len(targets), -1, dtype=np.int16)
    primal = np.zeros((len(targets), transport.size))
    actions = []
    calls = 0
    call_wall = 0.
    max_residual = 0.
    joint_calls = 0
    screen_rejections = 0
    normalized = np.divide(targets, transport.online, out=np.zeros_like(targets),
                           where=transport.online > 0)

    def verify(action, index):
        nonlocal calls, call_wall, max_residual, screen_rejections
        start = perf_counter()
        plan, error = transport.primal(demands - action, targets[index], epsilon)
        calls += 1
        call_wall += perf_counter() - start
        if plan is not None:
            first_residual = max(abs(action.sum() - p0), np.max(-action, initial=0),
                                 np.max(action - transport.caps, initial=0))
            max_residual = max(max_residual, error, float(first_residual))
            require(first_residual < 1e-9, "first-step primal residual")
        else:
            screen_rejections += 1
        return plan

    while np.any(assignment < 0):
        uncovered = np.flatnonzero(assignment < 0)
        source = int(np.argmax(hits[:, uncovered].sum(axis=1)))
        action = sources[source]
        candidate = hits[source, uncovered]
        if joint_calls < 6 and candidate.sum() < len(uncovered):
            anchor = int(uncovered[candidate][0])
            other = uncovered[~candidate]
            distance = np.abs(normalized[other] - normalized[anchor]).sum(axis=1)
            pair = np.r_[anchor, other[np.argmin(distance)]]
            joint_calls += 1
            shared = transport.joint(demands, p0, targets[pair], epsilon)
            if shared is not None:
                joint_rank = transport.rank_terms(demands - shared)
                joint_hits = band_violation(transport.online,
                                            np.repeat(joint_rank, len(uncovered), axis=0),
                                            np.full(len(uncovered), residual_energy),
                                            targets[uncovered], epsilon) <= 2e-10
                if joint_hits.sum() > candidate.sum():
                    action, candidate = shared, joint_hits
        covered = 0
        for index in uncovered[candidate]:
            plan = verify(action, index)
            if plan is not None:
                primal[index] = plan
                assignment[index] = len(actions)
                covered += 1
        if covered == 0:
            index = int(uncovered[0])
            action = sources[index]
            plan = verify(action, index)
            require(plan is not None, ("offline first action failed primal certification", index))
            assignment[index] = len(actions)
            primal[index] = plan
        actions.append(action)
    return np.stack(actions), assignment, primal, {
        "lp_checks": calls, "lp_wall_s": call_wall, "joint_lps": joint_calls,
        "screen_rejections": screen_rejections, "max_primal_residual": max_residual,
    }


def lower_witness(transport, demands, p0, targets, epsilon):
    lo, hi = transport.singleton_intervals(demands, p0, targets, epsilon)
    a = np.maximum(lo[:, None, :], lo[None, :, :])
    b = np.minimum(hi[:, None, :], hi[None, :, :])
    # The positive margin is conservative for the observed scales.
    margin = 1e-8
    conflicts = ((a - b > margin).any(axis=-1) | (a.sum(axis=-1) > p0 + margin)
                 | (b.sum(axis=-1) < p0 - margin))
    np.fill_diagonal(conflicts, False)
    return greedy_packing(conflicts), int(conflicts.sum()) // 2


def compute(job, smoke=False):
    ident, phase, tag, n, replicate, ratio, urgency = job
    raw = OUT / ("smoke" if smoke else "raw")
    summary_path = raw / f"{ident}.json"
    archive_path = raw / f"{ident}.npz"
    if summary_path.is_file() and archive_path.is_file():
        return read_json(summary_path)
    clock = Timer()
    count = 14 if smoke else 100
    fleet = make_depot(tag, n, replicate, ratio, urgency)
    samples, boundary = boundary_family(fleet, tag, n, replicate, count)
    profile_int = np.stack([sample[1] for sample in samples])
    source_int = np.stack([sample[2] for sample in samples])
    weights = np.stack([sample[3] for sample in samples])
    targets, sources = profile_int[:, 1:] / UNIT, source_int / UNIT
    demands, p0 = fleet.demands / UNIT, fleet.p0 / UNIT
    transport = Transport(fleet.caps / UNIT, fleet.ends, HORIZON)
    rank = transport.rank_terms(demands - sources)
    arrays = {"profiles_int": profile_int, "source_first_int": source_int, "weights": weights,
              "future_lp_car": transport.row, "future_lp_slot": transport.col + 1}
    rows = []
    epsilons = EPSILONS if phase == "scaling" else (.02,)
    for j, epsilon in enumerate(epsilons):
        timer = Timer()
        actions, assignment, plans, resource = greedy_menu(transport, demands, p0, targets,
                                                           sources, rank, epsilon)
        packing, edges = lower_witness(transport, demands, p0, targets, epsilon)
        require(0 < len(packing) <= len(actions) <= count, "empirical packing and cover order")
        arrays.update({f"actions_{j}": actions, f"assignment_{j}": assignment, f"plans_{j}": plans})
        rows.append({
            "run_id": ident, "experiment": phase, "benchmark": tag, "n": n,
            "replicate": replicate, "epsilon": epsilon, "scenarios": count,
            "power_ratio": float(fleet.caps.max() / fleet.caps.min()),
            "mean_utilization": float(np.mean(fleet.demands / ((fleet.ends + 1) * fleet.caps))),
            "urgency": urgency or "mixed", "menu_upper": len(actions), "bits_upper": bit_length(len(actions)),
            "menu_lower": len(packing), "bits_lower": bit_length(len(packing)),
            "conflict_edges": edges, "failures": 0, **resource, **timer.read(),
        })
        rows[-1]["packing"] = packing
    np.savez_compressed(archive_path, **arrays)
    report = {"fleet": fleet.compact(), "weight_families": [v[0] for v in samples],
              "rows": rows, "resources": clock.read(), **boundary}
    write_json(summary_path, report)
    return report


def aggregate(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    result = []
    for group, samples in sorted(groups.items()):
        one = dict(zip(keys, group), fleets=len(samples))
        for field in ("menu_upper", "bits_upper", "menu_lower", "bits_lower"):
            pop = [row[field] for row in samples]
            for tag, func in (("mean", np.mean), ("median", np.median), ("p95", lambda x: np.quantile(x, .95)),
                              ("max", max)):
                one[f"{field}_{tag}"] = float(func(pop))
        one["mean_utilization"] = float(np.mean([row["mean_utilization"] for row in samples]))
        one["failures"] = sum(row["failures"] for row in samples)
        result.append(one)
    return result


def combine(reports, clock):
    rows = [row for value in reports for row in value["rows"]]
    all_scaling = [row for row in rows if row["experiment"] == "scaling"]
    for tag in COUNTS:
        write_csv(OUT / f"scaling_benchmark_{tag.lower()}.csv",
                  [{k: v for k, v in row.items() if k != "packing"}
                   for row in all_scaling if row["benchmark"] == tag])
    scaling = aggregate(all_scaling, ("benchmark", "n", "epsilon"))
    hetero = aggregate([row for row in rows if row["experiment"] == "heterogeneity"], ("power_ratio",))
    urgency = aggregate([row for row in rows if row["experiment"] == "urgency"], ("urgency",))
    write_csv(OUT / "heterogeneity_ablation.csv", hetero)
    write_csv(OUT / "urgency_ablation.csv", urgency)
    write_json(OUT / "scaling_summary.json", {
        "seed": MASTER_SEED, "scale_units_per_kW": UNIT, "fleet_count": len(reports),
        "scaling_fleets": dict(A=120, B=60), "ablation_fleets": dict(heterogeneity=80, urgency=60),
        "scenario_instances": sum(len(x["weight_families"]) for x in reports),
        "verified_scenario_epsilon_instances": sum(row["scenarios"] for row in rows),
        "failures": sum(row["failures"] for row in rows),
        "lp_checks": sum(row["lp_checks"] for row in rows),
        "joint_lps": sum(row["joint_lps"] for row in rows),
        "screen_rejections": sum(row["screen_rejections"] for row in rows),
        "max_explicit_primal_residual_kw": max(row["max_primal_residual"] for row in rows),
        "mean_lp_check_ms": 1000 * sum(row["lp_wall_s"] for row in rows) /
                            sum(row["lp_checks"] for row in rows),
        "boundary_highs_checks": sum(x["boundary_highs_checks"] for x in reports),
        "boundary_max_objective_gap": max(x["boundary_max_objective_gap"] for x in reports),
        "method": {"boundary": "exact specialized LP in 0.0001 kW units; six independent HiGHS checks per fleet",
                   "cover": "source-action greedy coverage plus up to six two-profile joint HiGHS centers per tolerance",
                   "lower": "singleton projection and common-sum interval certificates"},
        "resources": {**clock.read(), "worker_cpu_s": sum(x["resources"]["process_cpu_s"] for x in reports),
                      "worker_wall_s_sum": sum(x["resources"]["wall_s"] for x in reports)},
        "scaling": scaling, "heterogeneity": hetero, "urgency": urgency,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    timer = Timer()
    jobs = job_list()
    if args.smoke:
        jobs = [jobs[0], next(job for job in jobs if job[0] == "scale_B_n100_r00")]
    (OUT / ("smoke" if args.smoke else "raw")).mkdir(exist_ok=True)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(compute, job, args.smoke): job[0] for job in jobs}
        for j, future in enumerate(as_completed(futures), 1):
            ident = futures[future]
            value = future.result()
            results[ident] = value
            if j % 10 == 0 or j == len(jobs) or args.smoke:
                print(f"EXP-4 {j}/{len(jobs)} fleets, last {ident}, "
                      f"{value['resources']['wall_s']:.3f}s, "
                      f"covers {[row['menu_upper'] for row in value['rows']]}", flush=True)
    if not args.smoke:
        combine([results[job[0]] for job in jobs], timer)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
