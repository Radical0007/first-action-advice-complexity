"""Paired, depot-resampled uncertainty for Benchmark D ordering contrasts."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.benchmarks import MASTER_SEED
from common.io import read_json, require, write_csv, ROOT


OUT = ROOT / "exp5b_anchored_controller"
BOOTSTRAPS = 4000


def main():
    reference = read_json(OUT / "exp5b_summary.json")
    methods = [tuple(m) for m in reference["d_methods"]]
    strata = {}
    for row in reference["d_paired_contrasts"]:
        key = row["benchmark"], row["n"]
        if key not in strata:
            tag, n = key
            samples = sorted((OUT / "raw").glob(f"{tag}_n{n}_*.npz"))
            require(len(samples) == 15, ("Benchmark D cluster size", key))
            slabs = []
            for file in samples:
                with np.load(file) as arr:
                    slabs.append(arr["single_errors"])
            strata[key] = np.stack(slabs)
    rows = []
    for index, original in enumerate(reference["d_paired_contrasts"]):
        row = original.copy()
        x = strata[row["benchmark"], row["n"]]
        p, q = (methods.index((row[key], row["bits"])) for key in ("menu", "ablation"))
        per_fleet = (x[:, q] - x[:, p]).mean(axis=1)
        rng = np.random.default_rng([MASTER_SEED, 113, index])
        sampled = per_fleet[rng.integers(len(per_fleet), size=(BOOTSTRAPS, len(per_fleet)))].mean(axis=1)
        lo, hi = np.quantile(sampled, [.025, .975])
        require(np.abs(per_fleet.mean() - row["mean_advantage"]) < 1e-12, "paired mean mismatch")
        row.update({"fleets": len(per_fleet), "bootstrap_replicates": BOOTSTRAPS,
                    "mean_difference_ci95_lo": float(lo), "mean_difference_ci95_hi": float(hi)})
        rows.append(row)
    write_csv(OUT / "benchmark_d_cluster_intervals.csv", rows)
    print(f"{len(rows)} contrasts, {BOOTSTRAPS} paired bootstrap samples per contrast.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
