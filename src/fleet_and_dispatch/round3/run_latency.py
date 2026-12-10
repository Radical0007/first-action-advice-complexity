"""Same-call public construction and Dinkelbach encoding latency at three fleet sizes."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

THREADS={k:"1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}
os.environ.update(THREADS)
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np
import scipy

from common.benchmarks import MASTER_SEED,UNIT,boundary_family,make_depot
from common.control import values
from common.io import ROOT, Timer, read_json, require, write_csv, write_json
from common.transport import HIGHS_OPTIONS,Transport
from fleet_and_dispatch.exp5b_anchored_controller.anchored import select_anchored_code
from fleet_and_dispatch.round3.menus import A4C,ENERGY,build


OUT = ROOT / "exp8_round3_baselines_and_checks"
NS=(100,500,1000)
BITS=3
REPETITIONS=6


def hardware():
    if platform.system() != "Windows":
        return {"cpu_model_exact": [platform.processor() or platform.machine()],
                "logical_cores": os.cpu_count(), "physical_cores": None,
                "os": platform.platform(), "architecture": platform.machine(),
                "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "highs_method": "scipy.optimize.linprog(method='highs')", "highs_options": HIGHS_OPTIONS,
                "threads": {k: os.environ[k] for k in THREADS},
                "warmup_targets_per_fleet": 1, "timed_phase_workers": 1}
    cmd=("[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)\n"
         "Get-CimInstance Win32_Processor | "
         "Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress")
    result=subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",cmd],capture_output=True,check=True)
    data=json.loads(result.stdout.decode("utf-8-sig"))
    cpus=data if isinstance(data,list) else [data]
    require(all(x["Name"] and x["NumberOfCores"]>0 for x in cpus),"WMI processor inventory")
    return {"cpu_model_exact":[x["Name"] for x in cpus],
            "physical_cores":sum(x["NumberOfCores"] for x in cpus),
            "logical_cores":sum(x["NumberOfLogicalProcessors"] for x in cpus),
            "cpu_packages":cpus,"os":platform.platform(),"architecture":platform.machine(),
            "python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,
            "highs_method":"scipy.optimize.linprog(method='highs')","highs_options":HIGHS_OPTIONS,
            "threads":{k:os.environ[k] for k in THREADS},"warmup_targets_per_fleet":1,"timed_phase_workers":1}


def path(n,rep,smoke):
    return OUT/("smoke_latency" if smoke else "raw_8d_latency") / f"n{n}_r{rep:02}.npz"


def timed(n,rep,smoke):
    fleet=make_depot("A",n,rep)
    c,d,ends=fleet.caps/UNIT,fleet.demands/UNIT,fleet.ends
    p0=fleet.p0/UNIT
    examples,_=boundary_family(fleet,"A",n,rep,REPETITIONS)
    tail=np.stack([x[1][1:] for x in examples])/UNIT
    if smoke:
        tail=tail[:1]
    t=Transport(c,ends,24)
    def run(target):
        a=build(A4C,c,ends,d,p0,BITS,ENERGY)
        score=values(t,np.maximum(0.,d-a),np.repeat(target[None],len(a),axis=0))
        selected,_=select_anchored_code(a,score,a[0])
        return a,score,selected
    warm,_,_=run(tail[0])
    require(len(warm)==2**BITS,"latency test expects full bit budget")
    actions,scores,codes,raw=[],[],[],[]
    for target in tail:
        before=perf_counter_ns()
        a=build(A4C,c,ends,d,p0,BITS,ENERGY)
        built=perf_counter_ns()
        s=values(t,np.maximum(0.,d-a),np.repeat(target[None],len(a),axis=0))
        code,_=select_anchored_code(a,s,a[0])
        after=perf_counter_ns()
        actions.append(a)
        scores.append(s)
        codes.append(code)
        raw.append([built-before,after-built,after-before])
    np.savez_compressed(path(n,rep,smoke),caps=c,ends=ends,demands=d,first_total=p0,
                        tail=tail,actions=np.stack(actions),scores=np.stack(scores),
                        codes=np.array(codes),nanoseconds=np.array(raw))
    return {"n":n,"replicate":rep,"samples":len(tail)}


def reference(n,rep,smoke):
    clock=Timer()
    with np.load(path(n,rep,smoke)) as a:
        c,d,ends=a["caps"],a["demands"],a["ends"]
        target,first,old,code,times=[a[k] for k in ("tail","actions","scores","codes","nanoseconds")]
    t=Transport(c,ends,24)
    rows=[]
    refer=[]
    for j,(p,menu,expected,m) in enumerate(zip(target,first,old,code,strict=True)):
        scores=np.array([t.direct_minimax(np.maximum(0.,d-x),p) for x in menu])
        difference=float(np.max(np.abs(scores-expected),initial=0.))
        idx,_=select_anchored_code(menu,scores,menu[0])
        require(difference<1e-9 and abs(scores[idx]-expected[m])<1e-9,
                ("same-call scores differ from sparse primal LP",n,rep,j,difference))
        total=times[j]
        require(total[2]==total[0]+total[1],"noncontiguous build/encode clocks")
        rows.append({"n":n,"replicate":rep,"target":j,"bits":BITS,"menu_size":len(menu),
                     "build_ms":total[0]/1e6,"encode_ms":total[1]/1e6,
                     "total_build_plus_encode_ms":total[2]/1e6,
                     "max_sparse_highs_gap":difference,"selected_code":int(m)})
        refer.append(scores)
    np.save(path(n,rep,smoke).with_suffix(".direct.npy"),np.stack(refer))
    return rows,clock.read()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference-workers",type=int,default=7)
    parser.add_argument("--smoke",action="store_true")
    opt=parser.parse_args()
    master=Timer()
    (OUT/("smoke_latency" if opt.smoke else "raw_8d_latency")).mkdir(exist_ok=True)
    host=hardware()
    jobs=[(n,j) for n in NS for j in range(10)] if not opt.smoke else [(100,0)]
    timer=Timer()
    for n,j in jobs:
        timed(n,j,opt.smoke)
        if j==9 or opt.smoke:
            print(f"8D n={n} same-call timings recorded",flush=True)
    measured=timer.read()
    timer=Timer()
    results={}
    with ProcessPoolExecutor(max_workers=opt.reference_workers) as pool:
        tasks={pool.submit(reference,*key,opt.smoke):key for key in jobs}
        for i,x in enumerate(as_completed(tasks),1):
            results[tasks[x]]=x.result()
            if i%5==0 or i==len(tasks):
                print(f"8D {i}/{len(tasks)} sparse primal LP reference fleets checked",flush=True)
    if opt.smoke:
        return
    data=[x for key in jobs for x in results[key][0]]
    cpu=sum(results[key][1]["process_cpu_s"] for key in jobs)
    summary=[]
    for n in NS:
        group=[r for r in data if r["n"]==n]
        require(len(group)==60,"per-size latency denominator")
        record={"n":n,"bits":BITS,"fleets":10,"targets_per_fleet":6,"complete_calls":len(group),
                "direct_highs_lp_checks":sum(x["menu_size"] for x in group),
                "max_sparse_highs_gap":max(r["max_sparse_highs_gap"] for r in group)}
        for key in ("build_ms","encode_ms","total_build_plus_encode_ms"):
            data1=[r[key] for r in group]
            record.update({f"{key}_mean":float(np.mean(data1)),f"{key}_p95":float(np.quantile(data1,.95)),
                           f"{key}_max":max(data1)})
        summary.append(record)
    write_csv(OUT/"joint_latency_raw.csv",data)
    write_csv(OUT/"joint_latency.csv",summary)
    write_json(OUT/"hardware.json",host)
    write_json(OUT/"latency_results.json",{"status":"COMPLETED","failures":0,"seed":MASTER_SEED,"table":summary,
        "calls":len(data),"max_dinkelbach_highs_gap":max(r["max_sparse_highs_gap"] for r in data),
        "method":"Timed one public A4C(3) codebook, rank/minimax scores for all candidates, and lexicographic selection "
                 "in one call. Transport geometry instantiated before the timing. Primal HiGHS reference after the latency run.",
        "hardware":host,"resources":{**master.read(),"timed_phase":measured,"reference_phase":timer.read(),
                                      "worker_cpu_s":cpu}})
        

if __name__=="__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
