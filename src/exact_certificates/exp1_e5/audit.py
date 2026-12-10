"""Read-only verification of E5 skeleton, archived plans and strict cuts."""
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.io import audit_main, read_json, records, require, CERTIFICATES
from common.verify import hoffman, integer_plan


OUT = CERTIFICATES / "exp1_e5"
CAPS = (20, 20, 30, 80, 78)
DEMANDS = (90, 170, 375, 1320, 1599)
ENDS = (8, 16, 24, 32, 40)


def cuts_of(profile, action, i, direction):
    all_energy = sum(DEMANDS)
    yield "D", "S", all_energy, all_energy
    for t, p in enumerate(profile):
        yield f"t{t}", "D", p, p
    for j, (cap, d, end) in enumerate(zip(CAPS, DEMANDS, ENDS)):
        yield "S", f"i{j}", d, d
        for t in range(end + 1):
            gated = t == 0 and ((j == i) == (direction == 1))
            yield f"i{j}", "gate" if gated else f"t{t}", 0, cap
    lo = action[i] + 1 if direction == 1 else profile[0] - action[i] + 1
    yield "gate", "t0", lo, max(all_energy, lo)


def verify_slice(p0, suffix, s):
    curves = list(records(OUT / f"curves_e5{suffix}.jsonl"))
    require(len(curves) == len({tuple(r["power"]) for r in curves}) == 103, "curve population")
    marks = [(0, c // 2, c) for c in CAPS]
    geometry = {a: ["vertex", -1] for a in product(*marks) if sum(a) == p0}
    vertices = len(geometry)
    for i in range(5):
        for left in product(*marks[:i]):
            for right in product(*[(0, c) for c in CAPS[i + 1:]]):
                coordinate = p0 - sum(left) - sum(right)
                if 0 < coordinate < CAPS[i] and coordinate != CAPS[i] // 2:
                    geometry[left + (coordinate,) + right] = ["edge", i]
    require(len(geometry) == 103, "independent geometry enumeration")
    for i, curve in enumerate(curves):
        action = curve["action"]
        require(curve["index"] == i and curve["geometry"] == geometry.pop(tuple(action))
                and curve["power"][0] == p0 and curve["direction_0_deficit"] == 0, "curve identity")
        integer_plan(CAPS, DEMANDS, ENDS, curve["power"], 0, 1, action, curve["plans"])
    require(not geometry, "missing geometry")
    profile = {(i, j, sign) for i in range(103) for j in range(5) for sign in (-1, 1)}
    gaps = []
    for row in records(OUT / f"cuts_e5{suffix}.jsonl"):
        key = row["index"], row["vehicle"], row["direction"]
        profile.remove(key)
        r = curves[key[0]]
        gaps.append(hoffman(cuts_of(r["power"], r["action"], key[1], key[2]), row["cut"]))
    require(not profile and len(gaps) == 1030, "missing cuts")
    require(s["max_flow_calls"] == len(curves) + len(gaps) and s["min_cut_deficit"] == min(gaps)
            and vertices == s["vertices"] and s["p020"] == p0,
            "summary denominator")
    return {"exact_plans_verified": len(curves), "hoffman_cuts_verified": len(gaps),
            "min_cut_deficit": min(gaps), "p020": p0, "vertices": vertices, "scale": 20}


def audit():
    summary = read_json(OUT / "summary.json")
    primary = verify_slice(114, "", summary)
    alternate = verify_slice(116, "_p0116", summary["nondegenerate_control"])
    require(primary["vertices"] == 3 and alternate["vertices"] == 0, "registered slice geometry")
    return {**primary, "nondegenerate_control": alternate}


if __name__ == "__main__":
    audit_main(OUT, audit)
