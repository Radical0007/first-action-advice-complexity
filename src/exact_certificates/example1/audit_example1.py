"""Independently verify Example 1 with rational electricity accounting and integer cuts."""
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.io import read_json, require, CERTIFICATES
from common.verify import hoffman


OUT = CERTIFICATES / "example1"
EXPECTED = {
    "A": ((1,0,Q(1,2),1,1,1),(1,0)),
    "B": ((1,2,Q(3,2),0,0,0),(0,1)),
    "C": ((1,2,0,1,Q(1,2),0),(Q(1,2),Q(1,2))),
}


def arcs(p,a,i,direction):
    # This network is reconstructed independently of both the solver and the generator.
    yield "D","S",9,9
    for t,x in enumerate(p):
        yield f"t{t}","D",x,x
    group = {i} if direction==1 else {1-i}
    threshold = a[i]+1 if direction==1 else 3-a[i]
    yield "gate","t0",threshold,9
    for j,(d,end) in enumerate(zip((3,6),(2,5),strict=True)):
        yield "S",f"i{j}",d,d
        for t in range(end+1):
            node = "gate" if t==0 and j in group else f"t{t}"
            yield f"i{j}",node,0,2


def audit():
    receipt = read_json(OUT/"example1_certificate.json")
    require([receipt[k] for k in ("scale","c_scaled","d_scaled","ends","p0_scaled","zero_tolerance_menu")]
            ==[2,[2,2],[3,6],[2,5],2,3], "Example 1 state")
    now = {}
    gaps = []
    for r in receipt["instances"]:
        label = r["example"]
        p0,a0 = EXPECTED[label]
        p,a = r["p_scaled"],r["first_scaled"]
        require(tuple(Q(v,2) for v in p)==p0 and tuple(Q(v,2) for v in a)==a0 and label not in now,
                "wrong witness")
        plan = r["plans_scaled"]
        require([len(x) for x in plan]==[3,6] and [sum(x) for x in plan]==[3,6]
                and [x[0] for x in plan]==a and all(type(v) is int and 0<=v<=2 for row in plan for v in row),
                "infeasible individual row")
        actual = [sum(row[t] for row in plan if t<len(row)) for t in range(6)]
        require(actual==p, "infeasible aggregate")
        seen=set()
        for case in r["cuts"]:
            k=case["car"],case["sign"]
            require(k not in seen and k in set(product((0,1),(-1,1))), "duplicate or invalid cut direction")
            seen.add(k)
            gaps.append(hoffman(arcs(p,a,*k),case["cut"]))
        require(len(seen)==4, "cut direction missing")
        now[label]=[str(Q(v,2)) for v in a]
    require(set(now)==set(EXPECTED) and len(gaps)==12
            and receipt["feasible_controls"]==3 and receipt["strict_integer_cuts"]==12, "certificate denominator")
    # Integral/extreme flows of the fixed integer target have integer coordinate optima.
    # The unit cuts therefore also exclude strictly smaller real perturbations.
    return {"status":"PASS","solver_calls":0,"plans":len(now),"cuts":len(gaps),
            "minimum_scaled_cut_gap":min(gaps),"singleton_first_actions":now,"m2_at_zero":3}


if __name__ == "__main__":
    print(json.dumps(audit(),ensure_ascii=False))
