"""Run the paired controller benchmark on the archived synthetic and JPL cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import os
from pathlib import Path
import sys

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.io import ROOT, Timer, read_json, require, write_csv, write_json
from common.statistics import rates
from fleet_and_dispatch.exp5b_anchored_controller.protocol import ROLL_FIELDS,describe_roll
from fleet_and_dispatch.round3.menus import (A4C,BASE,CONVEX,ENERGY,MENU_METHODS,PORTFOLIO,RANDOM,TIME)
from fleet_and_dispatch.round3.protocol import dynamic,method_set,single,static


OUT = ROOT / "exp8_round3_baselines_and_checks"
D_TAGS=("D-H","D-L","D-LH")
REGIMES=("Nominal","Stress-2.5x","Stress-Derate50")
REPLAY=ROOT/"exp6b_congested_real_trace/raw"
AB_SINGLE=method_set((1,2,3,4),(ENERGY,TIME))
D_SINGLE=method_set((3,))
SYN_ROLL=method_set((3,))
REAL_METHODS=method_set((1,2,3),base=(ENERGY,TIME))
TIE_PAIR=1e-12
BOOTSTRAPS=10000


def checkout(kind,key,smoke):
    directory=OUT/("smoke_a" if smoke else "raw_8a")
    name=f"{kind}_{key}"
    path=directory/f"{name}.json"
    return path,path.with_suffix(".npz")


def source_single(key):
    d=key.startswith("D-")
    root=ROOT/"exp5b_anchored_controller/raw"
    file=root/f"{key}.json"
    r=read_json(file)
    with np.load(file.with_suffix(".npz")) as a:
        target=a["targets"]
        old=a["single_errors"]
    c,demand,ends=[np.array(r["fleet"][x]) for x in ("c_units","d_units","ends")]
    b,n,rep=r["benchmark"],r["n"],r["replicate"]
    require((len(target),n)==(60,64) if d else (len(target),n)==(50,100),"archived protocol denominator")
    return c/1e4,ends,demand/1e4,target,r,old


def run_one(key,smoke):
    clock=Timer()
    c,e,d,p,r,old=source_single(key)
    methods=D_SINGLE if r["benchmark"] in D_TAGS else AB_SINGLE
    if smoke:
        p=p[:6]
    seed=[81,r["n"],r["replicate"],(list(D_TAGS)+["A","B"]).index(r["benchmark"])]
    result,info=single(c,e,d,p,methods,seed)
    original=read_json(ROOT/"exp5b_anchored_controller/exp5b_summary.json")
    ref=[tuple(a) for a in original["d_methods" if r["benchmark"] in D_TAGS else "single_methods"]]
    maximum=0.
    for m,b,anchor in methods:
        if m==A4C and anchor==ENERGY:
            i=methods.index((m,b,anchor))
            j=ref.index((m,b))
            maximum=max(maximum,float(np.max(np.abs(result["errors"][i]-old[j,:len(p)]),initial=0.)))
    require(maximum<1e-12,"energy-anchored A4C no longer matches accepted first-action values")
    return result,{"kind":"single","cohort":r["benchmark"],"n":r["n"],"replicate":r["replicate"],
                   "case":key,"scenarios":len(p),"methods":methods,"single":info,
                   "prior_a4c_gap":maximum,"resources":clock.read(),"failures":0}


def run_synthetic(key,smoke):
    clock=Timer()
    label,original=key.split("__",1)
    r=read_json(ROOT/"exp5b_anchored_controller/raw"/f"{original}.json")
    c,d,ends=[np.array(r["fleet"][x]) for x in ("c_units","d_units","ends")]
    with np.load(ROOT/"exp5b_anchored_controller/raw"/f"{original}.npz") as a:
        target=a[f"{label}_target"]
        source=a[f"{label}_peak_sub"]
    if smoke:
        target=target[:3]
    require(len(target)==(3 if smoke else 30),"paired rolling target denominator")
    cohort=f"{r['benchmark']}-{label}"
    data,info=static(c/1e4,ends,d/1e4,target,SYN_ROLL)
    old=read_json(ROOT/"exp5b_anchored_controller/exp5b_summary.json")
    prior_methods=[tuple(a) for a in old["rolling_methods"]]
    for m,b in ((A4C,3),("LLF",0)):
        method=m if m==A4C else ENERGY
        anchor=ENERGY if m==A4C else "causal"
        i=SYN_ROLL.index((method,b,anchor))
        j=prior_methods.index((m,b))
        require(np.max(np.abs(data["peak_sub"][i]-source[j,:len(target)]),initial=0.)<1e-11,
                ("synthetic replay changes accepted A4C or LLF metrics",key,m))
    return data,{"kind":"synthetic_rolling","case":original,"cohort":cohort,"n":r["n"],
                 "replicate":r["replicate"],"scenarios":len(target),"methods":SYN_ROLL,
                 "rolling":info,"resources":clock.read(),"failures":0}


def run_real(key,smoke):
    clock=Timer()
    r=read_json(REPLAY/f"{key}.json")
    expect=r["roll"]["sub_capacity_kw"]
    regime=r["regime"]
    actual=r["kind"]
    with np.load(REPLAY/f"{key}.npz") as a:
        d=a["demand"]
        target=a["target"]
        accepted=a["peak_sub"]
        if actual=="dynamic":
            rated,cap=a["rated"],a["capacity"].T
        else:
            ends,rated=a["ends"],a["caps"]
    if smoke:
        target=target[:(1 if actual=="dynamic" else 3)]
    seed=[83,REGIMES.index(regime),int(r["source_id"][-2:])]
    methods=REAL_METHODS
    if actual=="dynamic":
        data,info=dynamic(cap,d,target[0],rated,methods,expect)
        single_info=None
    else:
        snaps,single_info=single(rated,ends,d,target,methods,seed)
        data,info=static(rated,ends,d,target,methods,slot_hours=.5)
        data.update({f"single_{k}":v for k,v in snaps.items()})
    old=read_json(ROOT/"exp6b_congested_real_trace/exp6b_summary.json")
    prior=[tuple(x) for x in old["static_methods"]]
    compare=0.
    for m,b in ((A4C,1),(A4C,2),(A4C,3),("LLF",0)):
        a0=(m,b,ENERGY) if m==A4C else (ENERGY,0,"causal")
        i=methods.index(a0)
        j=prior.index((m,b))
        compare=max(compare,float(np.max(np.abs(data["peak_sub"][i]-accepted[j,:len(target)]),initial=0.)))
    require(compare<1e-11,("real replay changes accepted A4C/LLF fixed-rating metrics",key,compare))
    return data,{"kind":f"real_{actual}","case":key,"source_id":r["source_id"],"regime":regime,"target_family":r["shape"],
                 "date":r["date"],"n":r["n"],"scenarios":len(target),"methods":methods,"rolling":info,
                 "single":single_info,"prior_a4c_llf_peak_gap":compare,"resources":clock.read(),"failures":0}


def worker(kind,key,smoke):
    path,arr=checkout(kind,key,smoke)
    if path.exists() and arr.exists():
        cache=read_json(path)
        if cache.get("public_random_policy")==2:
            return cache
    if kind=="single":
        result,detail=run_one(key,smoke)
    elif kind=="synthetic_rolling":
        result,detail=run_synthetic(key,smoke)
    else:
        result,detail=run_real(key,smoke)
    np.savez_compressed(arr,**result)
    detail["archive"]=arr.relative_to(OUT).as_posix()
    detail["public_random_policy"]=2
    write_json(path,detail)
    return detail


def paired(a,b,seed,tie=TIE_PAIR):
    """Positive difference means A4C has a lower error; resample independent clusters."""
    require(a.shape==b.shape and a.ndim==2 and a.size>0,"paired array")
    difference=b-a
    d=difference.mean(axis=1)
    draws=np.random.default_rng(seed).integers(len(d),size=(BOOTSTRAPS,len(d)))
    low,high=np.quantile(d[draws].mean(axis=1),[.025,.975])
    return {"observations":difference.size,"clusters":len(d),"bootstrap_replicates":BOOTSTRAPS,
            "win":int(np.count_nonzero(difference>tie)),"tie":int(np.count_nonzero(np.abs(difference)<=tie)),
            "loss":int(np.count_nonzero(difference<-tie)),"mean_gain_pp":100*float(difference.mean()),
            "ci95_low_pp":100*float(low),"ci95_high_pp":100*float(high)}


def single_table(groups):
    output,pairs=[],[]
    for group,replicas in sorted(groups.items()):
        cluster=[]
        real=replicas[0]["kind"]=="real_static"
        for r in replicas:
            with np.load(OUT/r["archive"]) as a:
                field="single_errors" if real else "errors"
                codes="single_codes" if real else "codes"
                cluster.append((a[field],a[codes]))
        methods=[tuple(x) for x in replicas[0]["methods"]]
        stacked=np.stack([x[0] for x in cluster])
        code=np.stack([x[1] for x in cluster])
        region={"cohort":group[0],"target_family":group[1] if real else "Boundary",
                "n":None if real else replicas[0]["n"]}
        for k,(m,b,anchor) in enumerate(methods):
            row=stacked[:,k].ravel()
            output.append({**region,"method":m,"bits":b,"anchor":anchor,"fleet_clusters":len(replicas),
                "scenarios":len(row),**rates(row),"mean_build_ms":float(np.mean([r["single"]["menu_build_ms"][k] for r in replicas])),
                "mean_menu_size":float(np.mean([r["single"]["menu_sizes"][k] for r in replicas])),
                "intervention_rate":float(np.mean(code[:,k]>0))})
        if not real:
            for i,(m,b,anchor) in enumerate(methods):
                if m!=A4C:
                    continue
                options=[k for k,(r,bit,an) in enumerate(methods) if
                         (r in (PORTFOLIO,CONVEX,RANDOM) and (bit,an)==(b,anchor)) or r in (ENERGY,TIME)]
                for j in options:
                    label,bb,aa=methods[j]
                    test=paired(stacked[:,i],stacked[:,j],
                                [20261209,84,(list(D_TAGS)+["A","B"]).index(group[0]),i,j])
                    pairs.append({**region,"anchor":anchor,"a4c_bits":b,"comparator":label,"comparator_bits":bb,
                                  **test})
    return output,pairs


def roll_table(groups):
    r=[]
    method_days=[]
    for group,replicas in sorted(groups.items()):
        methods=[tuple(a) for a in replicas[0]["methods"]]
        rolled=[]
        for row in replicas:
            with np.load(OUT/row["archive"]) as a:
                one=({v:a[v] for v in ROLL_FIELDS},row["rolling"])
            rolled.append(one)
            if row["kind"]=="real_dynamic":
                for info,(_,_,a) in zip(describe_roll([one],[(m,b) for m,b,_ in methods],
                        {"regime":row["regime"],"date":row["date"],"source_id":row["source_id"],
                         "target_family":"OPSD"}),methods,strict=True):
                    method_days.append({**info,"anchor":a})
        key={"cohort":group[0],"target_family":group[1],"n":replicas[0]["n"]
             if not replicas[0]["kind"].startswith("real") else None}
        for info,(_,_,a) in zip(describe_roll(rolled,[(m,b) for m,b,_ in methods],key),methods,strict=True):
            r.append({**info,"anchor":a})
    return r,method_days


def combine(phase,results,timer):
    mandatory=phase=="core"
    solo, rolls={},{}
    for case in results:
        k=case["kind"]
        if k=="single":
            solo.setdefault((case["cohort"],"Boundary"),[]).append(case)
        elif k=="synthetic_rolling":
            rolls.setdefault((case["cohort"],case["cohort"].split("-")[-1]),[]).append(case)
        else:
            key=(case["regime"],case["target_family"])
            rolls.setdefault(key,[]).append(case)
            if case.get("single"):
                solo.setdefault(key,[]).append(case)
    one,contrast=single_table(solo)
    game,days=roll_table(rolls)
    if mandatory:
        write_csv(OUT/"baselines_single_step.csv",[r for r in one if r["cohort"] in ("A","B")])
        write_csv(OUT/"benchmark_d_extended.csv",[r for r in one if r["cohort"] in D_TAGS])
        write_csv(OUT/"baselines_single_step_pairs.csv",contrast)
        write_csv(OUT/"baselines_rolling.csv",[r for r in game if r["cohort"] not in REGIMES])
        write_csv(OUT/"acn_dynamic_baselines.csv",[r for r in game if r["cohort"] in REGIMES])
        write_csv(OUT/"acn_dynamic_by_day.csv",days)
    else:
        write_csv(OUT/"acn_static_single_step.csv",one)
        write_csv(OUT/"acn_static_rolling.csv",game)
    singles=[r for r in results if r.get("single")]
    rollouts=[r for r in results if r.get("rolling")]
    meta={"status":"COMPLETED","phase":phase,"failures":0,"cases":len(results),
          "single_scenarios":sum(r["scenarios"] for r in singles),
          "single_anchor_checks":sum(r["single"]["anchor_checks"] for r in singles),
          "max_single_sparse_highs_gap":max(r["single"]["direct_minimax_gap"] for r in singles),
          "max_single_anchor_deficit":max(r["single"]["max_anchor_deficit"] for r in singles),
          "single_sparse_highs_checks":sum(r["single"]["direct_minimax_checks"] for r in singles),
          "full_delivery_rollouts":sum(r["rolling"]["full_delivery"] for r in rollouts),
          "max_rollout_delivery_residual":max(r["rolling"]["max_delivery_residual"] for r in rollouts),
          "rolling_reference":"All scores versus p_ref; clip only the current total to implement the selected action.",
          "timing":"Wall clock per slot includes causal control, encoding, and table build when needed. "
                   "All menus skip constructing non-anchor entries when score(anchor) <= tie_tol.",
          "random_policy":"The random candidate stream is keyed only by a fixed deployment seed and the public "
                          "time-slot index. Private scoring or a skipped build cannot advance that stream.",
          "threshold_tie":1e-4,"single":one,"single_pairs":contrast,"rolling":game,
          "resources":{**timer.read(),"worker_cpu_s":sum(r["resources"]["process_cpu_s"] for r in results)}}
    write_json(OUT/f"baseline_results_{phase}.json",meta)


def jobs(phase):
    if phase=="static":
        return [("real_static",p.stem) for p in sorted(REPLAY.glob("snap*.json"))]
    single=[("single",f"{t}_n100_r{i:02}") for t in ("A","B") for i in range(10)]+[
            ("single",f"{t}_n64_r{i:02}") for t in D_TAGS for i in range(15)]
    rolling=[("synthetic_rolling",f"{z}__{t}_n100_r{i:02}") for t,z in
             (("A","boundary"),("B","boundary"),("A","smooth")) for i in range(10)]
    acn=[("real_dynamic",p.stem) for p in sorted(REPLAY.glob("dynamic*.json"))]
    return rolling+acn+single


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=("core","static"),default="core")
    parser.add_argument("--workers",type=int,default=9)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    timer=Timer()
    (OUT/("smoke_a" if args.smoke else "raw_8a")).mkdir(exist_ok=True)
    cases=jobs(args.phase)
    if args.smoke:
        cases=[("single","B_n100_r00"),("single","D-LH_n64_r00"),
               ("synthetic_rolling","smooth__A_n100_r00"),("real_dynamic","dynamic00_Stress-2.5x"),
               ("real_static","snap00_Stress-Derate50_Boundary")]
    else:
        require(len(cases)==(155 if args.phase=="core" else 150),"case denominator")
    result={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks={pool.submit(worker,*run,args.smoke):run for run in cases}
        for i,x in enumerate(as_completed(tasks),1):
            value=x.result()
            result[tasks[x]]=value
            if args.smoke or i%10==0 or i==len(cases):
                print(f"8A {args.phase} {i}/{len(cases)} {value['case']} {value['resources']['wall_s']:.2f}s",
                      flush=True)
    if not args.smoke:
        combine(args.phase,[result[x] for x in cases],timer)


if __name__=="__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
