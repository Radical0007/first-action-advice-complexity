This index records the earlier benchmark release and its original numbering. The [current article index](README.md) describes the revised experiments.

# How Much Future Information Does Aggregate EV Charging Need?

*First-Action Advice Complexity and Tolerance-Induced Collapse*

Yi Jiang and Boling Wang<br>
School of Computer and Information Security, University of Emergency Management, Beijing 101601, China

In Example 1, two electric vehicles must share one unit of charging power now. One future demand profile requires giving all of it to the first vehicle, another requires giving it all to the second, and a third requires an equal split. The dispatcher sees the same fleet and current target in each case. How many bits must a coordinator who knows the future send so the dispatcher can choose a first action compatible with the rest of the schedule?

When all vehicles are present initially and each stays until its departure, their charging windows are nested. For these fleets, the worst-case number of bits grows linearly with fleet size under exact tracking. Allowing any fixed positive tracking tolerance gives an upper bound independent of fleet size. Each vehicle must still receive its required energy by its deadline and within its charging-rate limit. We compare the A4C controller with other dispatch rules at the same bit budget on simulated fleets and measured workplace charging sessions.

## Five-minute verification

From the repository root, run the following command with Python 3.10 or 3.11. It runs offline using only the standard library.

```sh
python verify_all.py
```

For Example 1, the verifier checks the three stored schedules and the 12 cut inequalities that force their first actions. It also checks the other exact certificates, the reported statistics and the file hashes. A successful run ends with `Solver calls: 0` and the elapsed time. To see the three allocations as exact fractions, run `python src/exact_certificates/example1/audit_example1.py`.

## Run the experiments

For numerical experiments, use Python 3.11 and install the pinned packages with `python -m pip install -r requirements.txt`. The guide includes two small runs that require no downloads, followed by commands for each full experiment. [Reproduction guide](docs/REPRODUCTION.md)

The workplace replay uses vehicle arrivals and charging demand measured at Caltech’s JPL site. An independent German grid series from Open Power System Data supplies the target shapes. [Data access and preprocessing](data_provenance/DATA_PROVENANCE.md)

## Find a result in the paper

The numbering below follows the ten-page manuscript. The 19-page technical report includes the full experimental tables and Appendices A and B, which begin on pages 17 and 18. [Technical report (PDF)](docs/EXTENDED_TECHNICAL_REPORT.pdf)

| Paper item | Result | Where to look |
| --- | --- | --- |
| Example 1 | Three futures that force three different first actions | [Schedules and strict cuts](certificates/example1/example1_certificate.json) |
| Theorem 1 | Which first actions suffice for exact tracking | [Ordered skeleton proof](docs/PROOF_DETAILS.md#theorem-1-ordered-skeleton-equivalence) · [E3 and E4 witnesses](certificates/skeleton/curves.jsonl) |
| Theorem 2 | Exact menu sizes and their growth with fleet size | [Counting recurrence](docs/PROOF_DETAILS.md#theorem-2-exact-extrema-and-the-prefix-recurrence) · [Bounds by fleet size](certificates/exp1_e5/bounds_table_n2_to_15.json) |
| Theorem 3 | A fleet-size-independent bound at positive tolerance | [Construction and boundary cases](docs/PROOF_DETAILS.md#theorem-3-public-finite-menu-for-positive-tolerance) |
| Theorem 4 | Coding lower bounds and the clone threshold | [Staircase and clone certificates](certificates/exp3_coding_lb) · [Proof](docs/PROOF_DETAILS.md#theorem-4-two-regimes-and-the-clone-threshold) |
| Proposition 1 | Intermittent availability can require infinitely many exact actions | [Two-vehicle counterexample](docs/PROOF_DETAILS.md#proposition-1-intermittent-availability) |
| Proposition 2 | Shared codebook, one-step guarantee and computational cost | [Score and tie rule](docs/PROOF_DETAILS.md#proposition-2-shared-codebook-and-score-bound) · [Count dynamic program](docs/ALGORITHM_SPEC.md#dinkelbach-count-dynamic-program) |
| Algorithm 1 | How A4C builds a menu and selects an action | [Algorithm specification](docs/ALGORITHM_SPEC.md) · [Menu implementation](src/fleet_and_dispatch/exp5b_anchored_controller/anchored.py) |
| Table I | Exact menus for E3, E4 and E5, and staircase bounds | [Tolerance sweep and coding results](docs/EXTENDED_EXPERIMENTS.md#exact-fibers-menus-and-cuts) |
| Table II | Equal-budget dispatch, workday replay and latency | [Dispatch comparisons](docs/EXTENDED_EXPERIMENTS.md#benchmark-d-and-equal-budget-dispatch) · [Workday results](docs/EXTENDED_EXPERIMENTS.md#jpl-sessions-and-independent-opsd-targets) · [Timing and payload](docs/EXTENDED_EXPERIMENTS.md#joint-encoder-latency-and-communication) |
| Fig. 1 | Ordered skeleton and four-class partition | [Figure](figures/fig1_mechanism.pdf) · [TikZ source](figures/fig1_mechanism.tex) |
| Fig. 2 | Certified advice bounds and normalized exact menu sizes | [Figure](figures/fig2_strict_phase_bounds.pdf) · [Bound data](results/phase_bounds.json) |
| Fig. 3 | Fleet size, charger-rate heterogeneity and ordering ablation | [Figure](figures/fig3_scaling_ablation_tsg.pdf) · [Scaling results](docs/EXTENDED_EXPERIMENTS.md#sampled-boundary-profiles-and-fleet-scaling) · [Ordering contrasts](results/benchmark_d_intervals.json) |
| Fig. 4 | Workplace replay and encoding latency | [Figure](figures/fig4_acn_round3_and_latency.pdf) · [Replay code](src/real_trace_replay/exp6b_congested_real_trace/run.py) · [Timing trials](results/joint_latency_trials.json) |

## Citation and license

The BibTeX entry gives the manuscript citation. The code and documentation use the MIT license. The charging and grid data have their own terms. [BibTeX](CITATION.bib) · [MIT license](LICENSE) · [Data attribution](data_provenance/DATA_PROVENANCE.md)
