"""Verify exact witnesses, reported totals and the release inventory offline."""
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from time import perf_counter

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))

from common.io import CERTIFICATES, read_json, require
from exact_certificates.enumeration.audit import check_archive
from exact_certificates.example1.audit_example1 import audit as example_audit
from exact_certificates.exp1_e5.audit import audit as e5_audit
from exact_certificates.exp2_tol_sweep.audit import audit as sweep_audit
from exact_certificates.exp3_coding_lb.audit import audit as coding_audit
from exact_certificates.grid_completion.audit import audit as grid_audit
from exact_certificates.refinement.audit import verify_refinement
from exact_certificates.skeleton.audit import audit as skeleton_audit
from render_documents import documents


def manifest():
    seen = set()
    for line in (BASE/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        expected, rel = line.split("  ", 1)
        f = (BASE/rel).resolve()
        require(f.is_relative_to(BASE) and rel not in seen and f.is_file(), "Invalid manifest entry " + rel)
        seen.add(rel)
        require(hashlib.sha256(f.read_bytes()).hexdigest() == expected, "SHA-256 mismatch for " + rel)
    require({"README.md","verify_all.py","docs/EXTENDED_TECHNICAL_REPORT.pdf"} <= seen, "Incomplete manifest")
    return len(seen)


def exact(s2, s3):
    ex = example_audit()
    ref = s3["modules"]["8B"]
    require(ref == read_json(CERTIFICATES/"example1/example1_certificate.json") and
            [ex["plans"],ex["cuts"],ex["m2_at_zero"]] ==
            [ref["feasible_controls"],ref["strict_integer_cuts"],ref["zero_tolerance_menu"]], "Example 1 summary")
    print(f"PASS Example 1: {ex['plans']} plans and {ex['cuts']} strict Hoffman cuts.")
    hist = s2["historical_audit"]["results"]
    for name, receipt in [("FLEX_S01",check_archive(CERTIFICATES/"enumeration")),
                          ("FLEX_S02",skeleton_audit(CERTIFICATES/"skeleton"))]:
        expected = hist[name]["receipt"]
        if name == "FLEX_S01":
            source = read_json(BASE/"results/source_checks.json")["compressed_certificate"]
            archive = BASE/source["file"]
            plain = gzip.decompress(archive.read_bytes())
            require(hashlib.sha256(plain).hexdigest() == source["uncompressed_sha256"] and
                    receipt["sha256"][archive.name] == source["release_gzip_sha256"] and
                    expected["sha256"][archive.name] == source["original_gzip_sha256"], "Fiber serialization")
            expected = {**expected, "sha256": {**expected["sha256"], archive.name: source["release_gzip_sha256"]}}
        require(json.loads(json.dumps(receipt)) == expected, "Ordered-skeleton audit mismatch")
    print("PASS integer enumeration and E3/E4 singleton constructions.")
    for module, file, check in [("exp1_e5","summary.json",e5_audit),
                                ("exp2_tol_sweep","sweep_summary.json",sweep_audit),
                                ("exp3_coding_lb","summary.json",coding_audit)]:
        require(read_json(CERTIFICATES/module/file) == s2["modules"][module], "Archived module differs: "+module)
        old = s2["exact_audits"][module]
        result = check()
        require(all(old[k] == v for k,v in result.items()) and old["solver_calls"] == 0, "Audit mismatch: "+module)
        print("PASS " + {"exp1_e5":"both E5 zero-tolerance slices","exp2_tol_sweep":"rational grid, pair certificates and all E3 transitions",
                         "exp3_coding_lb":"staircase codes and clone thresholds"}[module] + ".")
    ref = read_json(CERTIFICATES/"refinement/e5_refinement.json")
    require(ref == s2["e5_refinement"], "Refinement summary differs")
    for row,item in zip(verify_refinement(),ref["results"],strict=True):
        require(row["epsilon"] == item["exact_fraction"] and row["menu_exact"] == item["menu_upper"],"E5 refinement counts")
    grid = grid_audit()
    print("PASS E5 refinements and supplemental cells: " + ", ".join(f"{e} = {r['menu']}" for e,r in grid.items()) + ".")


def close(a,b):
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14)


def percentile(values, q):
    v = sorted(values)
    pos = (len(v)-1)*q
    i = int(pos)
    return v[i] + (pos-i)*(v[min(i+1,len(v)-1)]-v[i])


def results(s2,s3):
    m = s2["modules"]
    a = s3["modules"]
    require(s2["status"] == s3["status"] == "COMPLETED" and s3["audit"]["status"] == "PASS", "Result status")
    require(all(r["failures"] == 0 for r in m.values()), "An archived experiment reported failures")
    sample = a["8C"]
    keys = {(r["n"],r["epsilon"],r["profiles"]) for r in sample["table"]}
    require(len(keys) == sample["cells"] == len(sample["table"]) and
            sum(r["transport_checks"] for r in sample["table"]) == sample["physical_primal_assignments"], "Sampling totals")
    for phase in a["8A"].values():
        for row in phase["rolling"]:
            require(row["full_delivery"] == row["scenarios"] and row["delivery_residual_max"] < 1e-9, "Delivery residual")
    original = m["exp5b_anchored_controller"]["d_paired_contrasts"]
    intervals = read_json(BASE/"results/benchmark_d_intervals.json")
    for row,primary in zip(intervals,original,strict=True):
        require(all(row[k] == v for k,v in primary.items()) and
                row["wins"] + row["ties"] + row["losses"] == row["scenarios"], "Benchmark D contrast")
    for row in [*a["8A"]["core"]["single_pairs"],*a["8D"]["daily"]["paired_contrasts"]]:
        require(row["win"]+row["tie"]+row["loss"] == row["observations"] and
                row["ci95_low_pp"] <= row["ci95_high_pp"], "Paired contrast")
    trials = read_json(BASE/"results/joint_latency_trials.json")
    lat = a["8D"]["latency"]
    require(len(trials) == lat["calls"] and len({(r["n"],r["replicate"],r["target"]) for r in trials})==len(trials),
            "Timing populations")
    for row in lat["table"]:
        group = [r for r in trials if r["n"]==row["n"]]
        require(len(group)==row["complete_calls"], "Timing group")
        gaps=[]
        for r in group:
            x,y,z=r["nanoseconds"]
            require(x+y==z and min(x,y)>=0 and len(r["scores"])==2**row["bits"] and
                    0<=r["selected_code"]<len(r["scores"]), "Timing or code")
            gaps.extend(abs(u-v) for u,v in zip(r["scores"],r["highs_scores"],strict=True))
        require(len(gaps)==row["direct_highs_lp_checks"] and max(gaps)==row["max_sparse_highs_gap"],"Primal gap")
        for j,tag in enumerate(("build_ms","encode_ms","total_build_plus_encode_ms")):
            vals=[r["nanoseconds"][j]/1e6 for r in group]
            require(all(close(x,row[tag+"_"+k]) for x,k in zip((fmean(vals),percentile(vals,.95),max(vals)),
                                                                ("mean","p95","max"))), "Joint clock aggregation")
    require(max(r["max_sparse_highs_gap"] for r in lat["table"])==lat["max_dinkelbach_highs_gap"], "Maximum gap")
    provenance=BASE/"data_provenance/data_provenance.json"
    require(hashlib.sha256(provenance.read_bytes()).hexdigest()==
            m["exp6_real_trace"]["data_provenance_sha256"]==m["exp6b_congested_real_trace"]["source_provenance_sha256"],
            "Replay provenance")
    clipping=m["exp6b_congested_real_trace"]["utilization"]
    for kind in ("static","dynamic"):
        pop=[r for r in clipping if r["kind"]==kind]
        require(len({r["sessions"] for r in pop})==1 and all(0<=r["clipped_sessions"]<=r["sessions"] for r in pop),
                "Regime population")
    for path,content in documents().items():
        require(path.read_text(encoding="utf8")==content, "Numerical document mismatch: " + path.name)
    print("PASS trial-level latency, sampling, fleet and day contrasts, clipping denominators, delivery and document tables.")


def main():
    start=perf_counter()
    entries=manifest()
    s2=read_json(BASE/"results/SUMMARY_ALL.json")
    s3=read_json(BASE/"results/summary_round3.json")
    exact(s2,s3)
    results(s2,s3)
    require(not any(k in sys.modules for k in ("scipy.optimize","numpy","scipy")), "Unexpected numerical backend in offline audit")
    print(f"PASS {entries} file hashes. Solver calls: 0. Elapsed: {perf_counter()-start:.3f} s.")


if __name__=="__main__":
    main()
