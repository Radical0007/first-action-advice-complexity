"""Read-only verification of every archived projection, primal and Hoffman cut."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from random import Random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.instances import FLEETS, input_curves
from common.io import audit_main, read_json, records, require, CERTIFICATES
from common.verify import integer_plan, pair_result


OUT = CERTIFICATES / "exp2_tol_sweep"


def independent_bounds(fleet, target, epsilon):
    den, num = epsilon.denominator, epsilon.numerator
    n = len(fleet.caps)
    full = (1 << n) - 1
    residual_upper, residual_lower = {}, {}
    first_total = fleet.p0 * den
    for mask in range(1, full):
        lo = hi = 0
        own = [i for i in range(n) if mask >> i & 1]
        for t, p in enumerate(target[1:], 1):
            ci = sum(fleet.caps[i] for i in own if fleet.ends[i] >= t)
            ck = sum(fleet.caps[i] for i in range(n) if fleet.ends[i] >= t)
            lo += max(0, (p - (ck - ci)) * den - ck * num)
            hi += min(ci * den, p * den + ck * num)
        own_d = sum(fleet.demands[i] for i in own) * den
        residual_upper[mask], residual_lower[mask] = own_d - lo, own_d - hi
    upper = {}
    for mask in range(1, full):
        c = sum(fleet.caps[i] * den for i in range(n) if mask >> i & 1)
        upper[mask] = min(c, first_total, residual_upper[mask],
                          first_total - residual_lower[full ^ mask])
    return upper


def three_boxes(fleet, targets, e):
    p0 = fleet.p0 * e.denominator
    u = [independent_bounds(fleet, p, e) for p in targets]
    return [[(p0 - bounds[7 ^ (1 << i)], bounds[1 << i]) for i in range(3)] for bounds in u]


def compatible_box(boxes, mask, p0):
    group = [box for i, box in enumerate(boxes) if mask >> i & 1]
    l = [max(row[i][0] for row in group) for i in range(3)]
    h = [min(row[i][1] for row in group) for i in range(3)]
    return all(a <= b for a, b in zip(l, h)) and sum(l) <= p0 <= sum(h)


def vertex_population(section, p0):
    hits = set()
    for i, j in combinations(range(3), 2):
        k = 3 - i - j
        x = {z for box in section for z in box[i]}
        y = {z for box in section for z in box[j]}
        for a, b in product(x, y):
            c = p0 - a - b
            hit = sum(1 << v for v, box in enumerate(section)
                      if box[i][0] <= a <= box[i][1] and box[j][0] <= b <= box[j][1]
                      and box[k][0] <= c <= box[k][1])
            if hit:
                hits.add(hit)
    subfamilies = set()
    for hit in hits:
        mask = hit
        while mask:
            subfamilies.add(mask)
            mask = (mask - 1) & hit
    full = (1 << len(section)) - 1
    states = {0}
    for steps in range(1, len(section) + 1):
        states = {s | h for s in states for h in hits}
        if full in states:
            return len(subfamilies), steps
    raise ValueError("no finite cover in the recorded section")


def validate_menu(path, fleet, targets, e, population, masks=None):
    observed = {}
    witnesses = {}
    count = 0
    for row in records(path):
        i, k = row["i"], row["slot"]
        require(0 <= i < len(targets) and 0 <= k < population, "menu witness ID")
        require(not (observed.get(k, 0) >> i & 1), "duplicate menu witness")
        observed[k] = observed.get(k, 0) | (1 << i)
        action = tuple(Fraction(a, row["scale_multiplier"]) for a in row["first"])
        require(witnesses.setdefault(k, action) == action, "different first actions for one code")
        integer_plan(fleet.caps, fleet.demands, fleet.ends, targets[i], e.numerator, e.denominator,
                     row["first"], row["plan"], scale=row["scale_multiplier"])
        count += 1
    require(set(observed) == set(range(population)), "menu code population")
    union = 0
    for mask in observed.values():
        union |= mask
    require(union == (1 << len(targets)) - 1, "menu misses a target")
    if masks is not None:
        require([observed[k] for k in range(population)] == masks, "menu masks disagree")
    return count


def check_projection(p0, n, a, b, r):
    full = (1 << n) - 1
    masks = range(1, 1 << (n - 1))
    up = [min(a[m], b[m]) for m in masks]
    lo = [p0 - min(a[m ^ full], b[m ^ full]) for m in masks]
    cert = r["projection_proof"]
    kind = cert["kind"]
    require(r["compatible"] == (kind == "point"), "projection certificate status")
    if kind == "interval":
        i = cert["normal"]
        require(0 <= i < len(lo) and lo[i] > up[i], "interval separation is not strict")
    elif kind == "point":
        q, den = cert["q"], cert["den"]
        require(len(q) == n - 1 and type(den) is int and den > 0 and all(type(x) is int for x in q),
                "rational vertex schema")
        for m, l, h in zip(masks, lo, up):
            s = sum(x for i, x in enumerate(q) if m >> i & 1)
            require(l * den <= s <= h * den, "invalid projected primal")
    else:
        require(kind == "farkas", "unknown projection certificate")
        k = len(lo)
        totals = [0] * (n - 1)
        rhs = 0
        for i, w in cert["weights"]:
            require(0 <= i < 2 * k and type(w) is int and w > 0, "invalid Farkas support")
            j = i % k
            sign = 1 if i < k else -1
            rhs += w * (up[j] if sign == 1 else -lo[j])
            for bit in range(n - 1):
                if (j + 1) >> bit & 1:
                    totals[bit] += w * sign
        require(not any(totals) and rhs < 0, "non-strict Farkas separation")


def audit():
    sweep = read_json(OUT / "sweep_summary.json")
    totals = Counter()
    for label, entries in sweep["sweeps"].items():
        fleet = FLEETS[label]
        targets = [curve["power"] for curve in input_curves(label)]
        count = len(targets)
        pairs = list(combinations(range(count), 2))
        for index, row in enumerate(entries):
            e = Fraction(row["epsilon_num"], row["epsilon_den"])
            key = f"{label}_{e.numerator}_{e.denominator}"
            detail = read_json(OUT / "raw" / f"{key}.json")
            require(detail["row"] == row, "row summary mismatch")
            if label == "E3":
                wanted = set(pairs)
                sections = three_boxes(fleet, targets, e)
                subsets, size = vertex_population(sections, fleet.p0 * e.denominator)
                require((subsets, size) == (row["feasible_subsets"], row["menu_upper"]),
                        "E3 independent geometric menu result")
            else:
                wanted = set(pairs if label == "E4" else Random(sweep["e5_sample_seed_base"] + index).sample(pairs, 50))
                facets = [independent_bounds(fleet, p, e) for p in targets]
                require([list(a.values()) for a in facets] == detail["subset_upper"], "fiber subset RHS")
            yes, no, checked = set(), set(), set()
            pair_file = OUT / "raw" / f"{key}_pairs.jsonl.gz"
            for (i, j), r in zip(pairs, records(pair_file), strict=True):
                require((i, j) == (r["i"], r["j"]), "pair population/order")
                (yes if r["compatible"] else no).add((i, j))
                if label != "E3":
                    check_projection(fleet.p0 * e.denominator, len(fleet.caps), facets[i], facets[j], r)
                    totals["exact_projection_pair_checks"] += 1
                result = r if label == "E3" else r.get("circulation")
                if result is None:
                    continue
                checked.add((i, j))
                require(result["compatible"] == r["compatible"], "cross-check differs from subset LP")
                gap = pair_result(fleet.caps, fleet.demands, fleet.ends, fleet.p0,
                                  [targets[i], targets[j]], e.numerator, e.denominator, result)
                totals["positive_pair_plans"] += 2 * (gap == 0)
                totals["hoffman_cuts"] += bool(gap)
            require(checked == wanted and len(yes) == row["compatible_pairs"]
                    and len(no) == row["incompatible_pairs"], "pair summary or sampling")
            if label != "E3":
                packing = detail["packing"]
                require(len(packing["members"]) == row["packing_lower"] and
                        all(pair in no for pair in combinations(sorted(packing["members"]), 2)),
                        "invalid packing witness")
                colors = packing["color_groups"]
                require(sorted(i for group in colors for i in group) == list(range(count))
                        and all(pair in yes for group in colors
                                for pair in combinations(sorted(group), 2)), "invalid coloring bound")
                if label == "E4":
                    require(len(colors) == len(packing["members"]), "E4 packing lacks a matching upper certificate")
            totals["grid_menu_plans"] += validate_menu(OUT / "raw" / f"{key}_menu.jsonl.gz", fleet, targets,
                                                       e, row["menu_upper"], detail["menu_masks"])
    row = next(r for r in sweep["sweeps"]["E3"] if Fraction(r["epsilon_num"], r["epsilon_den"]) == Fraction(1, 50))
    baseline = read_json(CERTIFICATES / "e3_reference.json")
    vals = [row[k] for k in ("compatible_pairs", "incompatible_pairs", "feasible_subsets", "menu_upper")]
    require(vals == [37, 18, 147, 2], "frozen TOL01 result differs")
    require([baseline[k] for k in ("compatible", "incompatible", "nonempty_intersections", "exact_finite_menu")]
            == vals, "frozen TOL01 audit result differs")
    fleet = FLEETS["E3"]
    targets = [r["power"] for r in input_curves("E3")]
    denom_bound = 3 * sum(fleet.online[1:])
    delta = Fraction(1, denom_bound**2 + 1)
    sections = {}

    def section(e):
        if e not in sections:
            sections[e] = three_boxes(fleet, targets, e), fleet.p0 * e.denominator
        return sections[e]

    thresholds = set()
    for mask, r in zip(range(1, 2048), records(OUT / "raw/e3_subfamily_thresholds.jsonl.gz"), strict=True):
        e = Fraction(r["eps"])
        require(mask == r["mask"] and e.denominator <= denom_bound, "subfamily threshold record")
        b, p0 = section(e)
        require(compatible_box(b, mask, p0), "infeasible at reported threshold")
        if e > 0:
            b, p0 = section(e - delta)
            require(not compatible_box(b, mask, p0), "earlier rational threshold exists")
        thresholds.add(e)
        totals["e3_exact_subfamily_thresholds"] += 1
    steps = read_json(OUT / "e3_critical_thresholds.json")
    found = []
    previous = 11
    for e in sorted(thresholds - {Fraction(0)}):
        b, p0 = section(e)
        _, now = vertex_population(b, p0)
        if now < previous:
            found.append((e, previous, now))
            previous = now
    declared = [(Fraction(r["epsilon"]), r["menu_before"], r["menu_at"]) for r in steps["step_transitions"]]
    require(found == declared and steps["single_action_threshold"] == "1/35", "E3 threshold completeness")
    for r in steps["step_transitions"]:
        totals["critical_menu_plans"] += validate_menu(OUT / r["plan_file"], fleet, targets,
                                                       Fraction(r["epsilon"]), r["menu_at"])
    return {**totals, "tol01_reproduction": vals, "e3_exact_steps": len(found), "e3_single_action": "1/35"}


if __name__ == "__main__":
    audit_main(OUT, audit)
