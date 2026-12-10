"""Nested boundary-scenario sensitivity on the first five archived Benchmark A fleets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.benchmarks import MASTER_SEED, UNIT, boundary_family, make_depot
from common.io import ROOT, Timer, bit_length, read_json, require, write_csv, write_json
from common.transport import Transport
from fleet_and_dispatch.exp4_scaling.run import greedy_menu, source_hits


OUT = ROOT / "exp8_round3_baselines_and_checks"
NS=(32,64,100)
SAMPLES=(100,200,500)
EPS=(0.,.01,.02)


def fleet_case(n,rep,smoke):
    timer=Timer()
    folder=OUT / ("smoke_c" if smoke else "raw_8c")
    tag=f"A_n{n}_r{rep:02}"
    record=folder / f"{tag}.json"
    archive=record.with_suffix(".npz")
    if record.exists() and archive.exists():
        return read_json(record)
    fleet=make_depot("A",n,rep)
    samples,performance=boundary_family(fleet,"A",n,rep,100 if smoke else 500)
    units=np.stack([x[1] for x in samples])
    c,d,ends=fleet.caps/UNIT,fleet.demands/UNIT,fleet.ends
    first=np.stack([x[2] for x in samples])
    weights=np.stack([x[3] for x in samples])
    old_file=ROOT/"exp4_scaling/raw"/f"scale_{tag}.npz"
    old=read_json(old_file.with_suffix(".json"))
    require(old["fleet"]==fleet.compact(),"archived fleet mismatches")
    with np.load(old_file) as a:
        require(np.array_equal(a["profiles_int"],units[:100])
                and np.array_equal(a["source_first_int"],first[:100])
                and np.array_equal(a["weights"],weights[:100]),"first 100 profile prefix differs")
    require(len(np.unique(units,axis=0))==len(units),"duplicate profile")
    t=Transport(c,ends,24)
    p=units[:,1:]/UNIT
    source=first/UNIT
    p0=fleet.p0/UNIT
    rank=t.rank_terms(d-source)
    arrays={"caps":c,"demands":d,"ends":ends,"profiles_int":units,"first_int":first,"weights":weights,
            "menu_car":t.row,"menu_slot":t.col+1}
    rows=[]
    for i,e in enumerate(EPS):
        hull_hits=source_hits(t,rank,d.sum()-p0,p,e)
        for k in ((100,) if smoke else SAMPLES):
            a, owner, primal, solver=greedy_menu(t,d,p0,p[:k],source[:k],rank[:k],e,hull_hits[:k,:k])
            reference=next((r["menu_upper"] for r in old["rows"] if r["epsilon"]==e),None) if k==100 else None
            require(len(a)==reference if k==100 else True,("100-profile menu disagrees with accepted run",n,rep,e,
                                                           len(a),reference))
            key=f"e{i}_k{k}"
            arrays.update({f"{key}_first":a,f"{key}_owners":owner,f"{key}_plans":primal})
            rows.append({"n":n,"replicate":rep,"epsilon":e,"profiles":k,"menu_upper":len(a),
                         "bits_upper":bit_length(len(a)),"reference_round1_menu":reference,
                         "max_highs_residual":solver["max_primal_residual"],"highs_checks":solver["lp_checks"],
                         "screen_rejections":solver["screen_rejections"],"arrays_key":key})
    np.savez_compressed(archive,**arrays)
    final={"id":tag,"fleet":fleet.compact(),"rows":rows,"resources":timer.read(),
           "reproduced_first_100":True,"boundary":performance,"failures":0}
    write_json(record,final)
    return final


def aggregate(results,timer):
    raw=[r for fleet in results for r in fleet["rows"]]
    table=[]
    for n in NS:
        for eps in EPS:
            for k in SAMPLES:
                records=[r for r in raw if (r["n"],r["epsilon"],r["profiles"])==(n,eps,k)]
                require(len(records)==5,"cell sample denominator")
                table.append({"n":n,"epsilon":eps,"profiles":k,"fleets":len(records),
                    "mean_menu_size":float(np.mean([r["menu_upper"] for r in records])),
                    "mean_bits":float(np.mean([r["bits_upper"] for r in records])),
                    "p95_bits":float(np.quantile([r["bits_upper"] for r in records],.95)),
                    "max_bits":max(r["bits_upper"] for r in records),
                    "max_highs_residual":max(r["max_highs_residual"] for r in records),
                    "transport_checks":sum(r["highs_checks"] for r in records)})
    write_csv(OUT/"sampling_sensitivity_fleets.csv",raw)
    write_csv(OUT/"sampling_sensitivity.csv",table)
    write_json(OUT/"sampling_results.json",{
        "status":"COMPLETED","failures":0,"seed":MASTER_SEED,"fleets":len(results),"cells":len(table),
        "distinct_boundary_profiles":sum(max(r["profiles"] for r in case["rows"]) for case in results),
        "physical_primal_assignments":sum(r["profiles"] for r in raw),
        "max_highs_residual":max(r["max_highs_residual"] for r in raw),
        "reproduced_baseline_cells":sum(r["reference_round1_menu"] is not None for r in raw),
        "table":table,"resources":{**timer.read(),"worker_cpu_s":sum(r["resources"]["process_cpu_s"] for r in results)},
    })


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    timer=Timer()
    jobs=[(n,j) for n in NS for j in range(5)] if not args.smoke else [(100,0)]
    (OUT/("smoke_c" if args.smoke else "raw_8c")).mkdir(exist_ok=True)
    result={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks={pool.submit(fleet_case,*job,args.smoke):job for job in jobs}
        for i,x in enumerate(as_completed(tasks),1):
            case=x.result()
            result[tasks[x]]=case
            print(f"8C {i}/{len(jobs)} {case['id']} {case['resources']['wall_s']:.2f}s",flush=True)
    if not args.smoke:
        aggregate([result[x] for x in jobs],timer)


if __name__=="__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
