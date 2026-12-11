# Reproducing the experiments

Run the commands from the repository root. The reference certificates are in `certificates/`, and the reported measurements are in `results/`. Experiment scripts write new files under `runs/`.

## Environment

The offline verifier needs only Python 3.10 or 3.11. For numerical experiments, use Python 3.11 and install the versions of NumPy, SciPy and Matplotlib specified in the repository.

```sh
python -m pip install -r requirements.txt
python verify_all.py
```

## Recompute tables and statistics

```sh
python src/render_documents.py --check
python src/check_statistics.py
python src/fleet_and_dispatch/round3/iteration_statistics.py --check
```

The first command rebuilds the numerical tables in memory. The second repeats the seeded fleet and workday bootstraps from the stored cluster records. The third counts dynamic-programming iterations on the original timing fleets and checks the recomputed candidate scores. The latency values in the paper come from the recorded trials. Rerunning the timing experiment measures the current machine. [Per-trial times and scores](../results/joint_latency_trials.json)

## Regenerate exact certificates

These experiments use the included fleet definitions and require no data downloads. To reproduce the opening example alone, run the first command and inspect `runs/example1/example1_certificate.json`. It contains the three schedules and the cuts that certify each forced allocation.

```sh
python src/exact_certificates/example1/run_example1.py
python src/exact_certificates/exp1_e5/run.py
python src/exact_certificates/exp2_tol_sweep/run.py
python src/exact_certificates/refinement/generate.py
python src/exact_certificates/grid_completion/generate.py
python src/exact_certificates/exp3_coding_lb/run.py
```

The original E5 sweep covers 13 tolerances. The numerical appendix identifies the additional certificate at 1/1000 and the two larger tolerances covered by reusing a feasible action. [Exact menu sizes and evidence for each tolerance](EXTENDED_EXPERIMENTS.md#exact-fibers-menus-and-cuts)

## Try a small dispatch run

The first command computes menus for two synthetic fleets. The second exercises the dynamic replay on a small synthetic case in memory. Both can run before downloading the measured data.

```sh
python src/fleet_and_dispatch/exp4_scaling/run.py --smoke --workers 1
python src/real_trace_replay/exp6_real_trace/run.py --dry-run
```

## Run the full dispatch and replay experiments

**Inputs.** Register with Caltech ACN-Data and set `ACN_API_TOKEN` in the shell running the downloader. It retrieves JPL sessions, the equipment configuration and the OPSD grid series into `runs/data/`. The second command checks the downloaded inputs against the recorded hashes. For a synthetic experiment that needs only grid shapes, the downloader also accepts `--grid-only`. [Access, dates and checksums](../data_provenance/DATA_PROVENANCE.md)

```sh
python src/real_trace_replay/exp6_real_trace/download.py
python src/real_trace_replay/check_inputs.py
```

**Fleet and controller benchmarks.** Run the scripts in the order shown. The bootstrap reads the per-fleet results from the anchored-controller run.

```sh
python src/fleet_and_dispatch/exp4_scaling/run.py
python src/fleet_and_dispatch/exp5_controller/run.py
python src/fleet_and_dispatch/exp5b_anchored_controller/run.py
python src/fleet_and_dispatch/exp5b_anchored_controller/bootstrap_d.py
```

**Workplace replay and engineering measurements.** Start with the nominal replay. The congested scenarios reuse its session and grid inputs. Keep the intermediate files for the equal-budget comparisons that follow.

```sh
python src/real_trace_replay/exp6_real_trace/run.py
python src/real_trace_replay/exp6b_congested_real_trace/run.py
python src/fleet_and_dispatch/exp7_engineering_scale/run.py
```

**Equal-budget comparisons, sampling and timing.** The daily analysis uses the dynamic replay records produced by the core comparison. The last command measures menu construction and encoding and checks the candidate scores against sparse linear programs.

```sh
python src/fleet_and_dispatch/round3/run_baselines.py --phase core
python src/fleet_and_dispatch/round3/run_baselines.py --phase static
python src/fleet_and_dispatch/round3/run_sampling.py
python src/fleet_and_dispatch/round3/analyze_days.py
python src/fleet_and_dispatch/round3/run_latency.py
```
