"""Reconstruct and certify the five-car singleton-fiber experiment."""
from collections import Counter
from dataclasses import replace
from math import log2, sqrt
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.counts import divergence, lower, rational_text, tight
from common.exact import schedule
from common.instances import E5, RESIDUES_E5
from common.io import Timer, bit_length, emit, open_lines, require, write_csv, write_json, ROOT


OUT = ROOT / "exp1_e5"


def certify(construction, fleet, suffix, expected_vertices):
    points = construction.intersections(fleet.caps, RESIDUES_E5, fleet.p0)
    geometry = Counter(label for _, label in points)
    require(len(points) == 103 and geometry[("vertex", -1)] == expected_vertices, "E5 skeleton counts")
    seen = set()
    cuts = []
    with open_lines(OUT / f"curves_e5{suffix}.jsonl", "w") as curves:
        for index, (action, shape) in enumerate(points):
            profile, plans, high, tied = construction.realize(fleet.caps, RESIDUES_E5, action)
            require(tuple(profile) not in seen, "duplicate E5 realization")
            seen.add(tuple(profile))
            future = [(p, p) for p in profile[1:]]
            control, cut = schedule(fleet, future)
            require(cut is None and control is not None, "E5 direction-zero infeasible")
            emit(curves, {"fleet": "E5", "index": index, "action": action, "geometry": shape,
                          "power": profile, "plans": plans, "high": high, "tied": tied,
                          "direction_0_deficit": 0})
            for i, a in enumerate(action):
                for direction in (-1, 1):
                    members = {i} if direction == 1 else set(range(5)) - {i}
                    minimum = a + 1 if direction == 1 else fleet.p0 - a + 1
                    plan, cut = schedule(fleet, future, threshold=(members, minimum))
                    require(plan is None and cut["deficit"] >= 1, (index, i, direction))
                    cuts.append({"index": index, "vehicle": i, "direction": direction, "cut": cut})
    with open_lines(OUT / f"cuts_e5{suffix}.jsonl", "w") as f:
        for row in cuts:
            emit(f, row)
    return {
        "p020": fleet.p0, "curves": len(seen), "vertices": expected_vertices,
        "vertex_actions": [a for a, (shape, _) in points if shape == "vertex"],
        "axis_interiors": [geometry[("edge", i)] for i in range(5)],
        "feasible_controls": len(seen), "infeasible_directions": len(cuts),
        "max_flow_calls": len(seen) + len(cuts), "min_cut_deficit": min(x["cut"]["deficit"] for x in cuts),
    }


def main():
    timer = Timer()
    from exact_certificates.skeleton import construct as construction
    primary = certify(construction, E5, "", 3)
    alternate = certify(construction, replace(E5, p0=116), "_p0116", 0)
    table = []
    for n in range(2, 16):
        lb, upper = lower(n), tight(n)
        require(lb <= upper, ("inconsistent bounds", n))
        table.append({"n": n, "D_n": divergence(n), "D_n_tight": upper, "M_n_lb": lb,
                      "bits_lb": bit_length(lb), "bits_ub": bit_length(upper),
                      "M_n_lb_over_3n": rational_text(lb, 3**n),
                      "D_n_tight_over_3n": rational_text(upper, 3**n),
                      "M_n_lb_over_3n_decimal": lb / 3**n, "D_n_tight_over_3n_decimal": upper / 3**n,
                      "unrounded_bits_gap": log2(upper / lb)})
    gap = log2(243 / (103 * sqrt(5)))
    require(gap <= .0774 and max(row["unrounded_bits_gap"] for row in table) <= gap, "gap bound")
    write_csv(OUT / "bounds_table_n2_to_15.csv", table)
    write_json(OUT / "bounds_table_n2_to_15.json", table)
    write_json(OUT / "summary.json", {
        **primary, "nondegenerate_control": alternate,
        "menu_size": 103, "bits": 7, "scale": 20, "failures": 0,
        "kappa_lb": "103/243", "kappa_lb_decimal": 103 / 243,
        "kappa_upper_decimal": 1 / sqrt(5), "uniform_unrounded_gap_bits": gap,
        "resources": timer.read(),
    })
    print("EXP-1  each slice has 103 controls, 1,030 exact negative directions.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
