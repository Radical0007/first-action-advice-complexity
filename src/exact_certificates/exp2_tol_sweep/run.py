"""Exact tolerance sweep and independently checkable finite-family certificates."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from itertools import combinations
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from common.exact import bands, pair, schedule
from common.fibers import FiberLP, enumerate_e4_vertices, greedy_cover, maximum_packing, milp_cover
from common.instances import FLEETS, input_curves
from common.io import (
    Timer, bit_length, emit, open_lines, read_json, require, write_csv, write_json, ROOT,
)
from common.verify import integer_plan
from exact_certificates.exp2_tol_sweep.three import action, all_thresholds, minimum_partition, project, transitions


OUT = ROOT / "exp2_tol_sweep"
GRID = tuple(Fraction(n, d) for n, d in (
    (0, 1), (1, 1000), (1, 500), (1, 200), (1, 100), (3, 200), (1, 50), (3, 100),
    (1, 25), (1, 20), (3, 50), (2, 25), (1, 10), (3, 20), (1, 5), (1, 4)))
E5_GRID = tuple(GRID[i] for i in (0, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15))
SEED = 20261209


def grid_row(label, epsilon, yes, no):
    return {"fleet": label, "epsilon_num": epsilon.numerator, "epsilon_den": epsilon.denominator,
            "epsilon": float(epsilon), "compatible_pairs": yes, "incompatible_pairs": no,
            "total_pairs": yes + no, "compatibility_rate": yes / (yes + no), "failures": 0}


def save_menu(path, label, epsilon, fleet, futures, targets, menu):
    seen = set()
    count = 0
    with open_lines(path, "w") as stream:
        for slot, (mask, vector, denominator) in enumerate(menu):
            grown = fleet.scaled(denominator)
            for index in range(len(targets)):
                if not mask >> index & 1:
                    continue
                first = list(vector)
                future = [(a * denominator, b * denominator) for a, b in futures[index]]
                primal, cut = schedule(grown, future, first=first)
                require(cut is None, ("projected menu action failed flow proof", label, str(epsilon), index))
                base = FLEETS[label]
                units = denominator * epsilon.denominator
                integer_plan(base.caps, base.demands, base.ends, targets[index],
                             epsilon.numerator, epsilon.denominator, first, primal, scale=units)
                emit(stream, {"fleet": label, "i": index, "slot": slot, "scale_multiplier": units,
                              "first": first, "plan": primal})
                count += 1
                seen.add(index)
    require(seen == set(range(len(targets))), ("incomplete menu primal coverage", label, epsilon))
    return count


def run_e3():
    timer = Timer()
    curves = input_curves("E3")
    base = FLEETS["E3"]
    targets = [row["power"] for row in curves]
    actions0 = [row["action"] for row in curves]
    answers = []
    for epsilon in GRID:
        clock = Timer()
        key = f"E3_{epsilon.numerator}_{epsilon.denominator}"
        fleet = base.scaled(epsilon.denominator)
        futures = [bands(base, p, epsilon)[1] for p in targets]
        boxes = [project(fleet, future) for future in futures]
        all_actions = [None] + [action(boxes, mask, fleet.p0) for mask in range(1, 2048)]
        optimal = minimum_partition(all_actions)
        old = [[a * epsilon.denominator for a in row] for row in actions0]
        old_masks = [sum(1 << i for i, box in enumerate(boxes)
                         if all(lo <= a <= hi for a, (lo, hi) in zip(vector, box))) for vector in old]
        min_old = len(greedy_cover(old_masks, 11))
        # Exhaustion of all subfamilies is small even for the old-action restriction.
        reuse_possible = [False] + [any(sub & hit == sub for hit in old_masks) for sub in range(1, 2048)]
        min_old = min(min_old, len(minimum_partition(reuse_possible)))
        yes = no = 0
        gaps = []
        with open_lines(OUT / "raw" / f"{key}_pairs.jsonl.gz", "w") as stream:
            for i, j in combinations(range(11), 2):
                cert = pair(fleet, futures[i], futures[j])
                require(cert["compatible"] == (all_actions[(1 << i) | (1 << j)] is not None),
                        ("E3 box/pair disagreement", key, i, j))
                yes += cert["compatible"]
                no += not cert["compatible"]
                if not cert["compatible"]:
                    gaps.append(cert["cut"]["deficit"])
                emit(stream, {"i": i, "j": j, **cert})
        menus = [(mask, all_actions[mask], 1) for mask in optimal]
        plans = save_menu(OUT / "raw" / f"{key}_menu.jsonl.gz", "E3", epsilon, fleet, futures, targets, menus)
        row = {**grid_row("E3", epsilon, yes, no),
               "menu_lower": len(optimal), "menu_upper": len(optimal),
               "bits_lower": bit_length(len(optimal)), "bits_upper": bit_length(len(optimal)), "exact": True,
               "tested_subsets": 2047, "feasible_subsets": sum(a is not None for a in all_actions),
               "uses_action_outside_original": any(a not in old for mask, a, _ in menus),
               "min_menu_using_original_actions": min_old, "new_action_required_for_optimum": min_old > len(optimal),
               "min_cut_deficit": min(gaps) if gaps else None, "menu_plans": plans, **clock.read()}
        write_json(OUT / "raw" / f"{key}.json", {"row": row, "boxes": boxes, "menu_masks": optimal,
                                               "original_action_hit_masks": old_masks})
        answers.append(row)
    two = next(row for row in answers if row["epsilon"] == .02)
    require([two[k] for k in ("compatible_pairs", "incompatible_pairs", "feasible_subsets", "menu_upper")]
            == [37, 18, 147, 2], "TOL01 acceptance")
    values, witness = all_thresholds(base, targets)
    exact_steps = transitions(values)
    critical = []
    for value in sorted(set(exact_steps.values()) - {Fraction(0)}):
        before = min(m for m, x in exact_steps.items() if x < value)
        after = min(m for m, x in exact_steps.items() if x <= value)
        fleet = base.scaled(value.denominator)
        future = [bands(base, p, value)[1] for p in targets]
        sections = [project(fleet, b) for b in future]
        feas = [None] + [action(sections, mask, fleet.p0) for mask in range(1, 2048)]
        chosen = minimum_partition(feas)
        require(len(chosen) == after, "min-max DP threshold check")
        file = f"E3_critical_{value.numerator}_{value.denominator}_menu.jsonl.gz"
        save_menu(OUT / "raw" / file, "E3", value, fleet, future, targets,
                  [(mask, feas[mask], 1) for mask in chosen])
        critical.append({"epsilon": str(value), "epsilon_dec": float(value), "menu_before": before,
                         "menu_at": after, "bits_at": bit_length(after), "plan_file": f"raw/{file}"})
    path = OUT / "raw" / "e3_subfamily_thresholds.jsonl.gz"
    with open_lines(path, "w") as stream:
        for mask in range(1, len(values)):
            emit(stream, {"mask": mask, "eps": str(values[mask]), "last_necessary_affine": witness[mask]})
    write_json(OUT / "e3_critical_thresholds.json", {
        "method": "Exact rational roots of necessary affine inequalities, followed by min-max partition DP",
        "checked_nonempty_subsets": 2047, "single_action_threshold": str(exact_steps[1]),
        "step_transitions": critical, "epsilon_for_at_most_m": {str(m): str(x) for m, x in exact_steps.items()},
    })
    return {"rows": answers, "resources": timer.read()}


def cover_large(label, fiber, candidate_points, packing):
    deadline = perf_counter() + 30
    count = len(fiber.lo)
    candidates = {}
    points_by_scale = {}
    for point, den in candidate_points:
        points_by_scale.setdefault(den, set()).add(tuple(point))
    for den, points in sorted(points_by_scale.items()):
        points = np.asarray(sorted(points), dtype=np.int64)
        for q, mask in zip(points, fiber.hit_masks(points, den)):
            if mask and mask not in candidates:
                candidates[mask] = (tuple(map(int, q)), den)
    initial = greedy_cover(candidates, count)
    packing_lb = len(packing["members"])
    lower = packing_lb
    complete = False
    optimum = None
    if label == "E4" and len(initial) > packing_lb:
        best, _, _ = milp_cover(candidates, count, 2)
        initial = best if len(best) < len(initial) else initial
        if len(initial) > packing_lb:
            complete = enumerate_e4_vertices(fiber, candidates, deadline - 4)
            best, solved, bound = milp_cover(candidates, count, max(.02, deadline - perf_counter()))
            if len(best) < len(initial):
                initial = best
            if complete:
                lower = max(lower, bound)
                if solved:
                    optimum = len(initial)
    if label == "E5" and len(initial) > packing_lb:
        best, _, _ = milp_cover(candidates, count, 2)
        if len(best) < len(initial):
            initial = best
    if optimum is not None:
        lower = optimum
    require(lower <= len(initial), "cover bound exceeds primal")
    menus = []
    pending = (1 << count) - 1
    for mask in initial:
        q, den = candidates[mask]
        physical = list(q) + [fiber.p0 * den - sum(q)]
        # E4 keeps all hits of each chosen action. E5 assigns one exact primal to every scenario.
        menus.append((mask if label == "E4" else mask & pending, physical, den))
        pending &= ~mask
    require(pending == 0, "cover mask population")
    return menus, lower, complete, len(candidates)


def run_large(label, epsilon, grid_index):
    clock = Timer()
    key = f"{label}_{epsilon.numerator}_{epsilon.denominator}"
    output = OUT / "raw" / f"{key}.json"
    if output.exists():
        cached = read_json(output)
        if cached.get("protocol") == 2:
            return cached["row"]
    curves = input_curves(label)
    base = FLEETS[label]
    targets = [row["power"] for row in curves]
    first = [np.asarray(row["action"][:-1], dtype=np.int64) * epsilon.denominator for row in curves]
    size = len(targets)
    fleet = base.scaled(epsilon.denominator)
    futures = [bands(base, p, epsilon)[1] for p in targets]
    fiber = FiberLP(fleet, futures)
    infeasible = np.zeros((size, size), dtype=bool)
    pairs = list(combinations(range(size), 2))
    flow_pairs = set(pairs if label == "E4" else Random(SEED + grid_index).sample(pairs, 50))
    candidate = [(q.tolist(), 1) for q in first]
    global_proof = fiber.test(fiber.lo.max(axis=0), fiber.hi.min(axis=0), first)
    global_action = ()
    if global_proof["kind"] == "point":
        candidate.append((global_proof["q"], global_proof["den"]))
        if global_proof["den"] == 1:
            global_action = (np.array(global_proof["q"]),)
    proof_count = {}
    with open_lines(OUT / "raw" / f"{key}_pairs.jsonl.gz", "w") as stream:
        for i, j in pairs:
            lo = np.maximum(fiber.lo[i], fiber.lo[j])
            hi = np.minimum(fiber.hi[i], fiber.hi[j])
            proof = fiber.test(lo, hi, (*global_action, first[i], first[j], (first[i] + first[j]) // 2))
            yes = proof["kind"] == "point"
            infeasible[i, j] = infeasible[j, i] = not yes
            if yes:
                candidate.append((proof["q"], proof["den"]))
            proof_count[proof["kind"]] = proof_count.get(proof["kind"], 0) + 1
            record = {"i": i, "j": j, "compatible": yes, "projection_proof": proof}
            if (i, j) in flow_pairs:
                exact = pair(fleet, futures[i], futures[j])
                require(exact["compatible"] == yes, ("subset LP and exact circulation disagree", key, i, j))
                record["circulation"] = exact
            emit(stream, record)
    pair_resources = clock.read()
    packing = maximum_packing(infeasible, 15 if label == "E5" else 30)
    if label == "E4":
        require(packing["exact"], ("E4 maximum packing MILP was not proved optimal", key))
    cover_clock = Timer()
    menus, lower, complete, candidates = cover_large(label, fiber, candidate, packing)
    cover_resource = cover_clock.read()
    plans = save_menu(OUT / "raw" / f"{key}_menu.jsonl.gz", label, epsilon, fleet, futures, targets, menus)
    no = int(infeasible.sum()) // 2
    row = {**grid_row(label, epsilon, len(pairs) - no, no),
           "flow_pair_checks": len(flow_pairs), "packing_lower": len(packing["members"]),
           "packing_upper": packing["upper"], "packing_exact": packing["exact"],
           "menu_lower": lower, "menu_upper": len(menus), "bits_lower": bit_length(lower),
           "bits_upper": bit_length(len(menus)), "exact": lower == len(menus),
           "menu_plans": plans, "cover_candidates": candidates, "complete_arrangement": complete,
           "pair_wall_s": pair_resources["wall_s"], "cover_wall_s": cover_resource["wall_s"], **clock.read()}
    write_json(output, {"protocol": 2, "row": row, "subset_upper": fiber.first_upper[:, 1:-1].tolist(),
                        "packing": packing, "projection_proof_counts": proof_count,
                        "menu_masks": [v[0] for v in menus]})
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    timer = Timer()
    (OUT / "raw").mkdir(exist_ok=True)
    jobs = [(label, eps, i) for label, grid in (("E4", GRID), ("E5", E5_GRID))
            for i, eps in enumerate(grid)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_large, *job): job for job in jobs}
        small = run_e3()
        rows = {"E3": small["rows"], "E4": [], "E5": []}
        print("EXP-2  E3 grid and all exact thresholds complete", flush=True)
        for future in as_completed(futures):
            label, eps, _ = futures[future]
            row = future.result()
            print(f"EXP-2  {label} at {float(eps):.2%}, cover [{row['menu_lower']}, {row['menu_upper']}], "
                  f"{row['wall_s']:.2f}s", flush=True)
            rows[label].append(row)
    for label, data in rows.items():
        data.sort(key=lambda row: row["epsilon"])
        write_csv(OUT / f"sweep_{label.lower()}.csv", data)
    write_json(OUT / "sweep_summary.json", {
        "failures": 0, "e5_sample_seed_base": SEED, "sweeps": rows,
        "critical": read_json(OUT / "e3_critical_thresholds.json"),
        "pair_decisions": {key: sum(x["total_pairs"] for x in data) for key, data in rows.items()},
        "pair_circulations": {"E3": 55 * 16, "E4": 528 * 16, "E5": 50 * 13},
        "grid_menu_plans": sum(x["menu_plans"] for data in rows.values() for x in data),
        "resources": {**timer.read(), "worker_cpu_s": sum(x["process_cpu_s"]
                      for key in ("E4", "E5") for x in rows[key])},
    })


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
