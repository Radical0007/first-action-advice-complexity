# How Much Future Information Does Aggregate EV Charging Need?

## First-Action Advice Complexity and Tolerance-Induced Collapse

**Yi Jiang and Boling Wang**  
School of Computer and Information Security, University of Emergency Management, Beijing 101601, China

This repository accompanies the manuscript prepared for *IEEE Transactions on Smart Grid*. At the first dispatch instant, an informed coordinator sends the index of a feasible vehicle-level action to a decoder that knows the fleet and the current aggregate target. For nested availability windows, exact tracking can require an advice budget that grows linearly with fleet size. Allowing a fixed positive tracking tolerance yields a fleet-size-independent upper bound while retaining individual energy, deadline and rate constraints. Exact certificates establish finite witnesses. Sampled fleets and workplace charging replays evaluate a practical low-bit protocol against same-budget alternatives.

## Five-minute verification

Use Python 3.11 for the pinned experimental environment. From the repository root run

```sh
python -m pip install -r requirements.txt
python verify_all.py
```

The fast audit is offline and uses the Python standard library. It reconstructs integer schedules, evaluates strict cut inequalities and projection certificates, enumerates finite covers, checks trial-level latency aggregates, regenerates numerical tables in memory and verifies the release hashes. It prints a PASS line for each family and returns exit code zero on success. The scientific packages are needed for the optional numerical replays.

## Paper-to-artifact traceability

Labels follow the **ten-page compact manuscript**. The **19-page extended technical report** includes the full experimental tables and Appendices A–B. Its numbering is local to that version. The linked experimental appendix also exposes the underlying ablations, intervals and day-level diagnostics. [Extended technical report](docs/EXTENDED_TECHNICAL_REPORT.pdf) · [Extended experiments](docs/EXTENDED_EXPERIMENTS.md)

| Compact paper | Claim or measurement | Code, certificate or figure |
|---|---|---|
| Example 1 | Three singleton first actions on one two-EV state | [Integer witness](certificates/example1/example1_certificate.json) · [Independent cut audit](src/exact_certificates/example1/audit_example1.py) |
| Theorem 1 | Ordered skeleton sufficiency and singleton necessity | [Construction](src/exact_certificates/skeleton/construct.py) · [E3/E4 cut audit](src/exact_certificates/skeleton/audit.py) · [Proof and boundary cases](docs/PROOF_DETAILS.md) |
| Theorem 2 | Exact extrema, general-position counts and the divergence bound | [Integer bounds](src/common/counts.py) · [E5 witness and alternate slice](certificates/exp1_e5) · [Prefix recurrence](docs/PROOF_DETAILS.md) |
| Theorem 3 | Dimension-free constructive upper bound for positive tolerance | [Constructive proof and capacity shield](docs/PROOF_DETAILS.md) · [Full Appendix B](docs/EXTENDED_TECHNICAL_REPORT.pdf) |
| Theorem 4 | Staircase words, finite coding lower bounds and clone transition | [Code and clone audit](src/exact_certificates/exp3_coding_lb/audit.py) · [Separation and primal certificates](certificates/exp3_coding_lb) |
| Proposition 1 | Intermittent non-nested windows force a continuum of singleton actions | [Explicit two-window argument](docs/PROOF_DETAILS.md) |
| Proposition 2 | Common codebook, one-step tie bound and complexity | [Public construction](src/fleet_and_dispatch/exp5b_anchored_controller/anchored.py) · [Information and tie rules](docs/ALGORITHM_SPEC.md) · [Count-DP](src/common/transport.py) |
| Algorithm 1 | A4C construction, silent anchor and code selection | [A4C and pruning](src/fleet_and_dispatch/exp5b_anchored_controller/anchored.py) · [Same-budget menus](src/fleet_and_dispatch/round3/menus.py) · [Algorithm specification](docs/ALGORITHM_SPEC.md) |
| Table I | Exact rational menus, pair compatibility and staircase codes | [Sweep](certificates/exp2_tol_sweep) · [E5 refinements](certificates/refinement) · [Staircase](certificates/exp3_coding_lb) · [Full numerical appendix](docs/EXTENDED_EXPERIMENTS.md) |
| Table II | Equal-budget dispatch, measured replay, latency and payload | [Baselines](src/fleet_and_dispatch/round3/run_baselines.py) · [Joint trials](results/joint_latency_trials.json) · [Communication accounting](src/fleet_and_dispatch/exp7_engineering_scale/run.py) · [Numerical appendix](docs/EXTENDED_EXPERIMENTS.md) |
| Fig. 1 | Ordered section and four-class partition | [Vector figure](figures/fig1_mechanism.pdf) · [Standalone source from the compact manuscript](figures/fig1_mechanism.tex) |
| Fig. 2 | Strict phase bounds and normalized exact extrema | [Vector figure](figures/fig2_strict_phase_bounds.pdf) · [Phase grid](results/phase_bounds.json) · [Exact bounds](certificates/exp1_e5/bounds_table_n2_to_15.json) · [Coding witnesses](certificates/exp3_coding_lb) |
| Fig. 3 | Sampled fleet scaling, rate heterogeneity and ordering ablation | [Vector figure](figures/fig3_scaling_ablation_tsg.pdf) · [Fleet scaling](src/fleet_and_dispatch/exp4_scaling/run.py) · [Ordering contrasts](results/benchmark_d_intervals.json) |
| Fig. 4 | ACN-JPL/OPSD replay and joint latency | [Vector figure](figures/fig4_acn_round3_and_latency.pdf) · [Congested replay](src/real_trace_replay/exp6b_congested_real_trace/run.py) · [Joint timing](src/fleet_and_dispatch/round3/run_latency.py) |

The first figure is a standalone rendering of the manuscript's inline TikZ drawing. Figures 2–4 are copies of the compact manuscript's PDFs. The additional external figures used only by the extended report are grouped separately. [Extended vector figures](figures/extended)

## Recompute statistics and numerical tables

```sh
python src/render_documents.py --check
python src/check_statistics.py
python src/fleet_and_dispatch/round3/iteration_statistics.py --check
```

The statistics check repeats the seeded fleet and day bootstraps from compact cluster records. The iteration diagnostic rebuilds the timing fleets and compares candidate scores with stored scores. Iteration counts and the three release-completed E5 cells are identified explicitly in the documentation. Raw joint times are retained from the published runs. Host-dependent timings in a new run will vary. [Trial records](results/joint_latency_trials.json) · [Score and pass definitions](docs/ALGORITHM_SPEC.md)

## Regenerate experiments

Commands below write new outputs under `runs/`. The included certificates and results retain the reference evidence. The exact experiments and the following synthetic smoke tests can run without trace downloads.

```sh
python src/exact_certificates/example1/run_example1.py
python src/exact_certificates/exp1_e5/run.py
python src/exact_certificates/exp2_tol_sweep/run.py
python src/exact_certificates/refinement/generate.py
python src/exact_certificates/grid_completion/generate.py
python src/exact_certificates/exp3_coding_lb/run.py
python src/fleet_and_dispatch/exp4_scaling/run.py --smoke --workers 1
python src/real_trace_replay/exp6_real_trace/run.py --dry-run
```

For the full engineering series, acquire the recorded observations and equipment configuration first. Set the registered token in the calling environment. Run each stage in the displayed order. Full-scale execution creates a substantially larger local working set than the release. [Input access, licenses, dates and SHA-256](data_provenance/DATA_PROVENANCE.md)

```sh
python src/real_trace_replay/exp6_real_trace/download.py
python src/real_trace_replay/check_inputs.py
python src/fleet_and_dispatch/exp4_scaling/run.py
python src/fleet_and_dispatch/exp5_controller/run.py
python src/fleet_and_dispatch/exp5b_anchored_controller/run.py
python src/fleet_and_dispatch/exp5b_anchored_controller/bootstrap_d.py
python src/real_trace_replay/exp6_real_trace/run.py
python src/real_trace_replay/exp6b_congested_real_trace/run.py
python src/fleet_and_dispatch/exp7_engineering_scale/run.py
python src/fleet_and_dispatch/round3/run_baselines.py --phase core
python src/fleet_and_dispatch/round3/run_baselines.py --phase static
python src/fleet_and_dispatch/round3/run_sampling.py
python src/fleet_and_dispatch/round3/analyze_days.py
python src/fleet_and_dispatch/round3/run_latency.py
```

## Citation and license

Use the manuscript citation template when citing this work. The authors' code and documentation are distributed under MIT. Provider terms govern the upstream observations. [BibTeX](CITATION.bib) · [MIT license](LICENSE) · [Data attribution](data_provenance/DATA_PROVENANCE.md)
