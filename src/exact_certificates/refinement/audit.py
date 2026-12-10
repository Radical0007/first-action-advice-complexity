"""Verify integer primal and Farkas witnesses and exhaust the remaining partitions."""
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.instances import E5, input_curves
from common.io import CERTIFICATES, read_json, records, require
from common.verify import integer_plan
from exact_certificates.refinement.coloring import anchored_coloring

ART = CERTIFICATES / "refinement"


def verify_refinement():
    data = read_json(ART / "e5_refinement.json")
    curves = input_curves("E5")
    audits = []
    for r in data["results"]:
        eps = Fraction(r["exact_fraction"])
        label = f"E5_{eps.numerator}_{eps.denominator}"
        row = read_json(CERTIFICATES / "exp2_tol_sweep/raw" / f"{label}.json")
        rhs = row["subset_upper"]
        graph = [[False] * len(curves) for _ in curves]
        for cell in records(CERTIFICATES / "exp2_tol_sweep/raw" / f"{label}_pairs.jsonl.gz"):
            i,j = cell["i"],cell["j"]
            graph[i][j] = graph[j][i] = not cell["compatible"]
        packing = r["packing"]
        require(all(graph[i][j] for i,j in combinations(packing,2)), "E5 lower packing")
        rejected = {}
        p0 = E5.p0 * eps.denominator
        for item in records(ART / r["negative_group_archive"]) if r["negative_group_archive"] else ():
            mask, proof = item["mask"], item["proof"]
            group = [rhs[i] for i in range(len(curves)) if mask>>i&1]
            upper = [min(row[j-1] for row in group) for j in range(1,16)]
            lower = [p0-min(row[(31^j)-1] for row in group) for j in range(1,16)]
            if proof["kind"] == "interval":
                q = proof["normal"]
                require(lower[q] > upper[q], "non-strict E5 interval conflict")
            else:
                require(proof["kind"] == "farkas", "unknown E5 group rejection")
                q = [0]*4
                bound = 0
                for j, w in proof["weights"]:
                    require(type(w) is int and w>0 and 0<=j<30, "invalid integer Farkas coefficient")
                    sign, label_m = (1 if j<15 else -1), j%15+1
                    bound += w * (upper[label_m-1] if sign > 0 else -lower[label_m-1])
                    for i in range(4):
                        q[i] += w*sign*(label_m>>i&1)
                require(bound < 0 and q == [0]*4, "non-strict grouped Farkas certificate")
            rejected[mask] = proof
        nodes = 0
        for k in range(len(packing),r["menu_upper"]):
            feasible, explored = anchored_coloring(graph, packing, k, rejected)
            require(not feasible, ("E5 rejected partition search", eps,k))
            nodes += explored
        found, groups = set(), {}
        for cert in records(ART / r["refined_primal_archive"]):
            i, s, j = cert["curve"], cert["scale"], cert["code"]
            require(0 <= i < len(curves) and i not in found, "refined curve twice assigned")
            found.add(i)
            action = tuple(Fraction(x,s) for x in cert["first"])
            require(groups.setdefault(j,action)==action, "refined code changed")
            integer_plan(E5.caps,E5.demands,E5.ends,curves[i]["power"],eps.numerator,eps.denominator,
                         cert["first"],cert["plan"],scale=s)
        require(len(found)==103 and len(groups)==r["menu_upper"]==r["menu_lower"], "final E5 interval")
        audits.append({"epsilon":r["exact_fraction"],"menu_exact":len(groups),"primal_plans":len(found),
                       "certified_rejected_groups":len(rejected),"partition_nodes":nodes})
    return audits


if __name__ == "__main__":
    print(json.dumps(verify_refinement(), indent=2))
