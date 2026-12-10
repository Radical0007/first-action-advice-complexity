"""Check the three supplemental E5 cells using integer arithmetic and nesting."""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.instances import E5, input_curves
from common.io import CERTIFICATES, read_json, records, require
from common.verify import integer_plan, pair_result
from exact_certificates.exp2_tol_sweep.audit import check_projection, independent_bounds


def audit():
    directory = CERTIFICATES / "grid_completion"
    entry = read_json(directory / "derived.json")
    epsilon = Fraction(entry["epsilon"])
    targets = [row["power"] for row in input_curves("E5")]
    facets = [independent_bounds(E5, target, epsilon) for target in targets]
    pairs = list(combinations(range(len(targets)), 2))
    yes = set()
    for pair, cell in zip(pairs, records(directory / entry["exclusions_file"]), strict=True):
        i, j = pair
        require((cell["i"], cell["j"]) == pair, "E5 supplemental pair order")
        check_projection(E5.p0 * epsilon.denominator, len(E5.caps), facets[i], facets[j], cell)
        if "circulation" in cell:
            circulation = cell["circulation"]
            require(circulation["compatible"] == cell["compatible"], "Projection and pair witness disagree")
            pair_result(E5.caps, E5.demands, E5.ends, E5.p0, [targets[i], targets[j]],
                        epsilon.numerator, epsilon.denominator, circulation)
        if cell["compatible"]:
            yes.add(pair)
    packing = entry["packing"]
    require(len(set(packing)) == len(packing) and set(packing) <= set(range(len(targets)))
            and all(pair not in yes for pair in combinations(sorted(packing), 2)), "E5 supplemental packing")
    groups, assigned = {}, set()
    for cert in records(directory / entry["cover_file"]):
        i, slot, scale = cert["curve"], cert["code"], cert["scale"]
        require(0 <= i < len(targets) and i not in assigned, "duplicate or invalid assignment")
        assigned.add(i)
        point = tuple(Fraction(a, scale) for a in cert["first"])
        require(groups.setdefault(slot, point) == point, "inconsistent common action")
        integer_plan(E5.caps, E5.demands, E5.ends, targets[i], epsilon.numerator, epsilon.denominator,
                     cert["first"], cert["plan"], scale=scale)
    require(len(assigned) == len(targets) and len(groups) == len(packing) == entry["menu_size"]
            and len(yes) == entry["compatible_pairs"], "supplemental E5 counts")
    report = {str(epsilon): {"menu": len(groups), "compatible": len(yes), "incompatible": len(pairs) - len(yes)}}
    source = Fraction(entry["nested_source_tolerance"])
    # Tight-source coverage by a single fixed action certifies every pair at a larger band.
    actions = set()
    indices = set()
    witness = CERTIFICATES / "exp2_tol_sweep" / "raw" / f"E5_{source.numerator}_{source.denominator}_menu.jsonl.gz"
    for row in records(witness):
        i, scale = row["i"], row["scale_multiplier"]
        integer_plan(E5.caps, E5.demands, E5.ends, targets[i], source.numerator, source.denominator,
                     row["first"], row["plan"], scale=scale)
        indices.add(i)
        actions.add(tuple(Fraction(a, scale) for a in row["first"]))
    require(len(actions) == 1 and indices == set(range(len(targets))), "single-action nesting witness")
    for eps in entry["nested_tolerances"]:
        require(Fraction(eps) >= source, "invalid nesting direction")
        report[eps] = {"menu": len(actions), "compatible": len(pairs), "incompatible": 0}
    return report


if __name__ == "__main__":
    print(audit())
