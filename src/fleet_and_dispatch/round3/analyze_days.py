"""Date-clustered paired analysis of identical ACN-JPL replay days."""
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.io import ROOT,Timer,read_json,require,write_csv,write_json
from fleet_and_dispatch.round3.menus import A4C,CONVEX,ENERGY,PORTFOLIO,TIME
from fleet_and_dispatch.round3.run_baselines import OUT,REGIMES,paired


def test(rows):
    table=[]
    stamp=[]
    contrasts=((ENERGY,0),(TIME,0),(PORTFOLIO,3),(CONVEX,3))
    for i,r in enumerate(REGIMES):
        index={(m,int(b),day):row for row in rows if row["regime"]==r
               for m,b,day in [(row["method"],row["bits"],row["date"])]}
        dates=sorted({key[-1] for key in index})
        stamp.append(tuple(dates))
        require(len(dates)==20,"day sample denominator")
        for b in (1,2,3):
            for j,(label,other) in enumerate(contrasts):
                for metric in ("peak_sub_mean","peak_online_mean"):
                    a=np.array([[float(index[A4C,b,day][metric])] for day in dates])
                    reference=np.array([[float(index[label,other,day][metric])] for day in dates])
                    sample=paired(a,reference,[20261209,85,i,b,j],tie=1e-10)
                    table.append({"regime":r,"method":A4C,"a4c_bits":b,
                                  "comparator":label,"comparator_bits":other,"metric":metric,
                                  "a4c_mean_percent":100*float(a.mean()),
                                  "comparator_mean_percent":100*float(reference.mean()),**sample})
    require(stamp[0]==stamp[1]==stamp[2],"regime day sets differ")
    return table,list(stamp[0])


def extremes(rows):
    records=[]
    for r in REGIMES:
        group=[a for a in rows if a["regime"]==r]
        days=sorted(set(x["date"] for x in group))
        # Two orderings: the paper's main 3-bit method and the largest method deviation on each day.
        models=[]
        for date in days:
            sample=[a for a in group if a["date"]==date]
            a4c=next(x for x in sample if (x["method"],x["bits"])==(A4C,"3"))
            high=max(sample,key=lambda x:float(x["peak_kw_max"]))
            models.extend([("A4C-3",a4c),("Any tested method",high)])
        for scope in ("A4C-3","Any tested method"):
            selected=sorted((x for name,x in models if name==scope),key=lambda a:(-float(a["peak_kw_max"]),a["date"]))[:3]
            for rank,x in enumerate(selected,1):
                name=x["source_id"]
                case=OUT/"raw_8a"/f"real_dynamic_{name}_{r}.json"
                meta=read_json(case)
                old=read_json(ROOT/"exp6_real_trace/raw"/f"{name}.json")["meta"]
                method=[v[:2] for v in meta["methods"]].index([x["method"],int(x["bits"])])
                with np.load(case.with_suffix(".npz")) as z:
                    y=z["deviation_kw"][method,0]
                    t=int(np.argmax(y))
                    ref=float(z["target"][0,t])
                    lo,hi=float(z["lower_total"][method,0,t]),float(z["upper_total"][method,0,t])
                    chosen=float(z["dispatched"][method,0,t])
                    on=float(z["online_kw"][t])
                    ratio=float(100*z["peak_online"][method,0])
                slot_start=old["start_utc_s"]+1800*t
                arrivals=sum(slot_start<=s<slot_start+1800 for s in old["connect_utc_s"])
                departures=sum(slot_start<=s<slot_start+1800 for s in old["disconnect_utc_s"])
                reason=("deadline_lower_bound" if ref<lo-1e-10 else "current_charge_acceptance_upper_bound"
                        if ref>hi+1e-10 else "no_binding_clip")
                hour=7+t//2
                minute=30*(t%2)
                dt=meta["rolling"]["slot_hours"]
                rated=meta["rolling"]["sub_capacity_kw"]
                records.append({"regime":r,"rank_scope":scope,"rank":rank,"date":x["date"],"method":x["method"],
                    "bits":int(x["bits"]),"time_local":f"{hour:02d}:{minute:02d}","peak_kw":float(y[t]),
                    "peak_pct_installation":100*float(y[t])/rated,
                    "at_kw_peak_pct_online":100*float(y[t])/on if on>0. else 0.,
                    "trajectory_max_pct_online":ratio,"p_ref_kw":ref/dt,"implemented_kw":chosen/dt,
                    "feasible_lower_kw":lo/dt,"feasible_upper_kw":hi/dt,
                    "observed_arrivals_in_slot":arrivals,"observed_departures_in_slot":departures,
                    "reason_label":reason,"port_rating_fraction":.5 if r=="Stress-Derate50" else 1.})
    return records


def main():
    timer=Timer()
    with (OUT/"acn_dynamic_by_day.csv").open(encoding="utf-8",newline="") as fp:
        rows=list(csv.DictReader(fp))
    require(len(rows)==840,"raw dynamic method-day population")
    paired_rows,days=test(rows)
    worst=extremes(rows)
    write_csv(OUT/"acn_dynamic_paired_statistics.csv",paired_rows)
    write_csv(OUT/"acn_dynamic_extreme_days.csv",worst)
    write_json(OUT/"daily_statistics_results.json",{
        "status":"COMPLETED","failures":0,"dates":days,"n_days_per_regime":20,"regimes":list(REGIMES),
        "method_days":len(rows),"paired_contrasts":paired_rows,"extreme_days":worst,
        "definition":"Paired difference is comparator minus A4C in percentage points. "
                     "Bootstrap resamples entire dates inside each regime. "
                     "Extreme-day ranks use largest kW deviation, independently of peak C_t ratio.",
        "resources":timer.read()})
    print(f"8D {len(paired_rows)} paired contrasts and {len(worst)} ranked day entries.")


if __name__=="__main__":
    main()
