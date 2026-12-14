# Reproducing the first-dispatch experiments

Run the commands below from the repository root. The tested environment used Python 3.11.18, NumPy 1.26.3, SciPy 1.14.1 and Matplotlib 3.9.4. The verification driver checks the release hashes, works in a temporary directory and leaves the files in this folder unchanged. Keep Python assertions enabled.

| Command | Scope |
| --- | --- |
| `python -B replication/verify.py --proof-only` | NumPy and the standard library. Checks the two-EV example, the exact-tracking bounds, the continuous coverage certificates and the replay aggregates. |
| `python -B replication/verify.py --output runs/audit` | Also tests the finite samples, checks the paired bootstrap and small theoretical instances, and regenerates the empirical figures. |
| `python -B replication/verify.py --rebuild --workers 4 --output runs/rebuilt` | Starts without any stored synthetic inputs, fitted menus or covering allocations in the temporary results folders. Regenerates them and runs the checks above. The repair constraints and slot orders in the construction code specify how to recover the final witnesses. |

The main figures appear in `certification/figures/choices.pdf` and `certification/figures/switches.pdf` under the chosen output directory. A third plot, `budgets.pdf`, reports coverage across all tested index lengths. All three are generated locally.

## From a fleet to a frozen menu

[The generator](../src/common/benchmarks.py) uses seed 20261209, family index 0 or 1, 100 EVs, replicate 100 through 119, and a channel. Channel 0 draws the vehicle data and the initial request. Channel 1 draws training weights. Channel 20261212 draws the held-out weights. A separate pilot study used earlier replicate numbers. Those observations do not enter the forty-fleet results.

* Family A samples 3.7, 7.2, 11 and 22 kW with probabilities 0.25, 0.35, 0.25 and 0.15. The last connected slot is uniform on 3–10 with probability 0.4 and on 11–24 otherwise. Utilization is uniform on 12–35%, 35–70% or 70–92% with respective probabilities 0.25, 0.50 and 0.25.
* Family B has 25 EVs in each of four groups. The first stays for 5–7 slots at about half utilization. The other three stay for 16–25 slots, with 1.1–2.9 slots of charge, 1.1–2.9 slots of idle time, or 38–62% utilization. Ratings span 3.7–74 kW.
* Each request is uniform in the central 30% of the feasible initial interval before rounding. Demand and power use a grid of 0.0001 in unit-length slots. The generator cycles through Gaussian, early-heavy, late-heavy, duck, alternating and pulse weights. It maximizes weighted future power at the given initial total and rejects repeated plans.

[The fit](experiments/menus/run.py) uses 50 plans per state. It minimizes the largest score under a common first action. When this exceeds 2%, the generating actions give a matrix of cross-scores. The first pair maximizing the sum in both directions seeds the groups. Ties in assignment go to the second seed. The fit allows one reassignment and refit. It then draws 450 distinct test plans per fleet.

The arrays in [results](experiments/menus/results) have one file per state. In each NPZ, `c`, `d`, `ends` and `p0` give the state. The integer `train` and `test` arrays include slot 0 and use 10,000 ticks per unit. `single` and `menu` store fitted powers in physical units. Row 0 of `test_errors` is the single minimax baseline. Remaining rows correspond to menu entries. The integer arrays under `results/certificates` use 10 billion ticks per unit. [The threshold audit](experiments/menus/certify.py) checks 50,400 decisions across the 18,000 test plans.

On A105 the initial pair served 46 training plans and 439 test plans. Reassigning by symmetric cross-scores gave a separate pair that served all 50 training plans. All validation counts retain the original pair. The descriptive interval in Section VII-B resamples 20 whole fleets within each family with replacement, preserving paired outcomes over 20,000 draws with seed 20261212.

## Comparing exact tracking with 2% on the same fleet

Run `python -B replication/certification/exact_tracking.py` for this check alone. It reads the fleet inputs and their initial requests in [the released arrays](experiments/menus/results), validates every forced vector and compares the results with [the per-fleet table](certification/exact_tracking.csv). The first message is a fixed-length index.

* `p0_ticks` uses units of 0.0001. Ratings, demands and initial requests are restored to the integer grid of the generator before any comparison. Equal endpoints are feasible. Reading the binary representation of a stored float as an exact rational can change a boundary decision.
* For each cutoff `s` before the last departure, consider subsets `J` of slots 1 through `s`. Fill each EV greedily in the order `J`, slot zero, slots after `s`, then the rest. Interchange slot zero and the block after `s` for a second schedule. When their initial totals bracket the requested total, a convex combination meets the request. Both schedules attain the maximum energy on `J` and also on its union with slot zero and the block after `s`. Any exact realization must attain these two maxima for each EV. For an EV leaving by `s`, subtracting its two maxima fixes its initial power.
* The script counts distinct forced vectors for each cutoff. It uses the largest count on each fleet separately, selecting the earliest cutoff in a tie. It never adds counts across cutoffs. Call that count `incompatible_plans`. The column `exact_bit_lower_bound` is the ceiling of its base-two logarithm. It is a lower bound, and the true optimum might be larger.
* `entries_at_2pct` and `bits_at_2pct` are certified **minima** over the entire feasible plan set, read from [the coverage table](certification/continuum/cover.csv). Run `replication/verify.py --proof-only` for the underlying certificates. Sample coverage plays no part in these two columns.

The earlier release [tsg-v1.0](https://github.com/Radical0007/first-action-advice-complexity/tree/tsg-v1.0) contains the same 40 input arrays and the same 2% certificates. This release adds the paired check and [finite tests of the horizon proof](certification/theory/horizon.py).

## Checking all feasible plans at 2%

[The coverage table](certification/continuum/cover.csv) distinguishes `training_min`, `rounded_original_covers_all` and `universal_min`. The first is the minimum for the 50 training plans. The second tests the frozen fitted menu after restoring its sum on the integer grid. The last allows the entries to change to cover all plans.

1. [Single allocations](certification/independent_zero/verify_zero.py) are checked by enumerating all slot subsets for the eight fitted singletons and six final witnesses. The audit performs 234,881,024 comparisons. A112 and A117 require a second entry. A107 and A116 work with a different singleton.
2. [Pairs](certification/independent_pairs/verify_pairs.py) are checked against Proposition 2. Every slot belongs to neither set, one or both. The time and three cumulative counts suffice to compute the marginal changes in both individual ranks, the intersection rank and the union rank. The search tests all four choices of capacity sides and prunes using upper bounds on the remaining increases. A zero gap respects the band. For A106 the two searches restrict the first set to at most one or at least two of slots 1–3.
3. [Conflicting plans](certification/conflicts.py) independently verify the scalar inequality in Appendix E. A bit set at position zero denotes slot 1. The first 34 lines of [the check table](certification/conflicts.csv) give one incompatible pair per fleet requiring advice. The last three lines cover all pairs of the plans plotted for A106. Divide `delta_ticks` and `weight_ticks` by 10,000. The integer margin is 50 times the former less the latter, so a positive value excludes a common real allocation at 2%.
4. [The construction](certification/construct.py) uses stored cut assignments as search inputs. The independent checks use the final actions, the fleet data and exact arithmetic. [The selection analysis](certification/selection.py) uses the unchanged fitted menus. For each fleet it picks the member with the most test passes for the fixed-member benchmark.

## Workday replay

The [aggregate records](experiments/replay/slots.csv) have one row per date, scenario and half-hour. They contain site totals, active vehicle counts, completed counts and attainable power limits. The three conditions share 20 dates, each with 28 slots. Each stress condition has 550 active slots. The input shapes use German net load from OPSD and ENTSO-E. The sessions come from JPL via ACN-Data. The two sources are independent.

[The analysis](experiments/replay/analyze.py) takes the maximum absolute error per date after dividing by either installed or online capacity. It excludes slots with zero denominator. It computes paired percentile intervals with 10,000 draws of 20 dates and seed sequence `[20261209, 85, scenario, 3, 0]`, with scenarios numbered 0 through 2 in table order.

To rerun the trajectories, obtain access to the underlying data using the [source instructions](../data_provenance/DATA_PROVENANCE.md). Use the registered ACN account in the local environment. Run the following commands once the environment is configured.

```sh
python -B src/real_trace_replay/exp6_real_trace/download.py
python -B src/real_trace_replay/check_inputs.py
python -B src/real_trace_replay/exp6_real_trace/run.py
python -B replication/experiments/replay/replay.py
python -B replication/experiments/replay/analyze.py --input runs/first_dispatch/slots.csv --out runs/first_dispatch/table.csv
```

The replay can also read an existing folder of 20 processed day files with `--source PATH`. Each day needs a matching `dynamicNN.npz` and `dynamicNN.json`. The default folder is `runs/exp6_real_trace/raw`. Each schedule starts from the same obligations. On the first difference between A4C and LLF evaluated on the A4C state, the first-switch policy takes the A4C action once. Subsequent LLF actions use its own residual demands. The replay checks the power boxes, clipped totals, departure feasibility and final energy deliveries. It writes only aggregate rows to the output CSV.

## First switch, late charging and choice of reference

The [daily error file](experiments/replay/reference_days.csv) reports peak errors for each of the 20 dates in all three scenarios and for three selections of the reference plan. Rows use day numbers 1–20 in chronological order. Only fleet-level statistics are included. The [means and counts](experiments/replay/reference_choice.json) also report numerical residuals.

Run the following checks with Python 3.10 or later from this branch. They use only the standard library and aggregate results.

```sh
python -B replication/experiments/replay/workday_checks.py .
python -B replication/experiments/replay/last_two_slots.py .
```

The first script checks the effect of retaining only the first nonzero index of each day. On September 6, LLF falls 8.76 kW short of the request. A4C has 14.63 kW more power available than LLF. The second script fixes all preceding A4C decisions. The last two active slots then have a fixed sum of powers. Sharing their signed imbalance in proportion to online capacity minimizes the larger absolute relative error, subject to the first slot's limits. This calculation permits a change in total power at that slot. Selecting a different A4C entry alone would leave the total unchanged.

### Reference plans with equal total deviation

Table II uses the feasible reference returned by HiGHS after minimizing total absolute deviation from the scaled signal (`published`). The other selections keep the same optimum, then minimize the maximum absolute deviation from the signal (`peak`) or the largest absolute change in reference power from one slot to the next (`ramp`). Each of the three solutions can still have ties. The comparisons below use the returned plans and the specified solver versions.

| Selection | Scenario | Mean site peak, LLF / A4C (%) | Mean online peak, LLF / A4C (%) | LLF days within 2% of site rating |
| --- | --- | --- | --- | --- |
| Table II | High demand | 2.328 / 1.564 | 9.514 / 10.987 | 11 |
| Table II | Derating | 2.065 / 1.265 | 9.247 / 12.718 | 12 |
| Peak | High demand | 0.426 / 0.010 | 1.460 / 0.138 | 18 |
| Peak | Derating | 0.461 / 0.051 | 2.507 / 0.728 | 18 |
| Ramp | High demand | 0.013 / 0.007 | 0.077 / 0.037 | 20 |
| Ramp | Derating | 0.043 / 0.018 | 0.281 / 0.127 | 20 |

All columns ending in `_pct` are percentages. For each alternative, `l1_gap` is the absolute difference from the optimal total deviation in kWh, and `residual` is the largest violation of an EV energy constraint or an EV-slot bound in kWh. The three columns in kW give the largest absolute change from the original plan and the secondary objective before and after optimization. Inapplicable entries are empty. Errors are calculated before rounding. The method named `first` uses only the first switch.

### Reconstructing the schedules

Use the pinned Python 3.11 environment and the processed days from the preceding section. Replace PATH with your input directory and choose new output filenames.

```sh
python -B replication/experiments/replay/workday_checks.py . --source PATH
python -B replication/experiments/replay/reference_choice.py . --source PATH --out means.json --daily peaks.csv
python -B replication/experiments/replay/workday_checks.py . --daily peaks.csv --summary means.json
```

The first command attributes 5.86 kW of the September 6 gain to three EVs that could still charge under A4C and 8.76 kW to the remaining EVs. Add `--time` to measure a batch of five runs per scenario. Each run covers 550 active half-hours after a warm-up day and times A4C including scoring and feasibility checks. The reported range covers two batches in each stress scenario and excludes reference planning, file access and network delays. Timing depends on the host.

The second command replays all three selections. It verifies all 1,680 rows of the original replay before reporting the alternatives. The third command recomputes the means and day counts and checks the comparisons used in Section VII-D.
