"""Generate the experimental appendix and refresh checked numerical tables in the proof and algorithm notes."""
import argparse
import ast
from fractions import Fraction as Q
from itertools import permutations, product
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.instances import FLEETS
from common.io import REPO, CERTIFICATES, read_json, require
from exact_certificates.skeleton.construct import intersections
from reporting.experiments import render
from reporting.tables import measured, table


def algorithm_tables():
    source = REPO / "src/fleet_and_dispatch/exp5b_anchored_controller/anchored.py"
    tree = ast.parse(source.read_text(encoding="utf8"))
    assigned = {node.targets[0].id:node.value for node in tree.body if isinstance(node,ast.Assign)
                and isinstance(node.targets[0],ast.Name)}
    expression = assigned["ORDERS"].args[0]
    prefix = ast.literal_eval(expression.left)
    dimensions = ast.literal_eval(expression.right.args[0].args[0].args[0])
    orders = list(dict.fromkeys([*prefix,*permutations(range(dimensions))]))
    words = [" ".join("SLHM"[x] for x in order) for order in orders]
    k = 8
    rows = [[i+1,words[i],i+k+1,words[i+k],i+2*k+1,words[i+2*k]] for i in range(k)]
    tilts = ast.literal_eval(assigned["TILTS"].args[0])
    it = read_json(REPO / "results/iteration_statistics.json")
    return {"orders":table(["Order","Classes","Order","Classes","Order","Classes"],rows),
            "tilts":table(["Generation order","L tilt","H tilt"],([i+1,f"{a:g}",f"{b:g}"] for i,(a,b) in enumerate(tilts))),
            "iterations":measured(it["groups"],"EVs=n|Candidate scores=candidates|Joint passes mean / max=joint_passes_mean joint_passes_max|Direction 0 updates mean / max=direction_0_updates_mean direction_0_updates_max|Direction 1 updates mean / max=direction_1_updates_mean direction_1_updates_max|Directional tests mean / max=directional_tests_mean directional_tests_max")}


def proof_tables():
    e5 = read_json(CERTIFICATES / "exp1_e5/summary.json")
    inputs=[(name,v,v.p0) for name,v in FLEETS.items()]
    inputs.append(("E5 alternate",FLEETS["E5"],e5["nondegenerate_control"]["p020"]))
    parameters, checks = [], []
    for name,f,p in inputs:
        c=f.caps
        r=tuple(d%a for d,a in zip(f.demands,c))
        points=intersections(list(c),r,p)
        scale=e5["scale"]
        def vec(v):
            return "(" + ", ".join(str(Q(x,scale)) for x in v) + ")"
        parameters.append([name,vec(c),vec(r),str(f.ends),vec(f.demands),str(Q(p,scale)),len(points)])
        if any(kind[0]=="vertex" for _,kind in points):
            continue
        prefix,residues=list(c[:-1]),r[:-1]
        sums=[sum(v) for v in product(*[sorted({0,a,z}) for a,z in zip(prefix,residues)])]
        q=p-c[-1]
        low=[len(intersections(prefix,residues,x)) for x in (p,q)]
        below=[sum(total<x for total in sums) for x in (p,q)]
        require(low[0]+low[1]+below[0]-below[1]==len(points),"prefix recurrence")
        checks.append([name,str(Q(p,scale)),str(Q(q,scale)),*low,*below,len(points)])
    return {"fleets":table(["Family","Rates c","Residues r","Latest slots T","Energies d","p0","Section size"],parameters),
            "recurrence":table(["Family","p","p minus last rate","f_m(p)","f_m(p-c)","V_m(p)","V_m(p-c)","f_(m+1)(p)"],checks)}


def refresh(document, generated):
    result=document
    for key, body in generated.items():
        start=f"<!-- {key} -->"
        end=f"<!-- end {key} -->"
        pattern=re.escape(start)+"(?:"+r".*?"+re.escape(end)+")?"
        require(result.count(start)==1, "missing numerical section "+key)
        result=re.sub(pattern,lambda match: start+"\n\n"+body+"\n\n"+end,result,flags=re.S)
    return result


def documents():
    docs=REPO/"docs"
    outputs={docs/"EXTENDED_EXPERIMENTS.md":render()}
    for name, fn in [("ALGORITHM_SPEC.md",algorithm_tables),("PROOF_DETAILS.md",proof_tables)]:
        path=docs/name
        outputs[path]=refresh(path.read_text(encoding="utf8"),fn())
    return outputs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true",help="compare in memory without rewriting documents")
    args=parser.parse_args()
    for path,content in documents().items():
        if args.check:
            require(path.read_text(encoding="utf8")==content,"outdated numerical tables in "+path.name)
        else:
            path.write_text(content,encoding="utf8",newline="\n")
    print("PASS numerical document tables.")


if __name__=="__main__":
    main()
