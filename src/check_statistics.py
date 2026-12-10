"""Recompute fleet- and day-cluster percentile intervals from public cluster statistics."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from common.io import REPO, read_json, require

RESULTS = REPO / "results"


def check_interval(means, row, seed, fields, multiplier):
    a = np.asarray(means)
    samples = np.random.default_rng(seed).integers(len(a), size=(row["bootstrap_replicates"], len(a)))
    result = [a.mean(), *np.quantile(a[samples].mean(axis=1), [.025, .975])]
    require(np.allclose(np.array(result) * multiplier, [row[k] for k in fields], atol=1e-11, rtol=0),
            "paired mean or bootstrap quantiles differ")


def run():
    summary = read_json(RESULTS / "summary_round3.json")["modules"]
    order = read_json(RESULTS / "benchmark_d_intervals.json")
    for i, (row, means) in enumerate(zip(order, read_json(RESULTS / "benchmark_d_cluster_means.json"), strict=True)):
        check_interval(means,row,[20261209,113,i],("mean_advantage","mean_difference_ci95_lo","mean_difference_ci95_hi"),1)
    score = summary["8A"]["core"]["single_pairs"]
    for row, cluster in zip(score, read_json(RESULTS / "single_step_clusters.json"), strict=True):
        check_interval(cluster["cluster_means"],row,cluster["seed"],("mean_gain_pp","ci95_low_pp","ci95_high_pp"),100)
        require(list(np.sum(cluster["cluster_outcomes"],axis=0)) == [row[k] for k in ("win","tie","loss")], "profile outcomes differ")
    daily = summary["8D"]["daily"]
    index = {(r["regime"],r["date"],r["method"],r["bits"]): r for r in read_json(RESULTS / "dynamic_day_peaks.json")}
    comparisons = ["LLF-Energy","LLF-Time","Priority-Portfolio-Menu","Convex-Interpolation-Menu"]
    for row in daily["paired_contrasts"]:
        regime, b = row["regime"], row["a4c_bits"]
        x = np.array([index[regime,day,row["comparator"],row["comparator_bits"]][row["metric"]]
                      - index[regime,day,"A4C-Menu",b][row["metric"]] for day in daily["dates"]])
        seed = [20261209,85,daily["regimes"].index(regime),b,comparisons.index(row["comparator"])]
        check_interval(x,row,seed,("mean_gain_pp","ci95_low_pp","ci95_high_pp"),100)
        require([int((x>1e-10).sum()),int((abs(x)<=1e-10).sum()),int((x< -1e-10).sum())] ==
                [row[k] for k in ("win","tie","loss")], "day outcomes differ")
    print(f"PASS {len(order)} ordering, {len(score)} single-step and {len(daily['paired_contrasts'])} daily intervals.")


if __name__ == "__main__":
    run()
