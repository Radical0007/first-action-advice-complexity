# Reproducing the first-dispatch experiments

Run the commands below from the repository root. The tested environment used Python 3.11.18, NumPy 1.26.3, SciPy 1.14.1 and Matplotlib 3.9.4. The verification driver checks the release hashes, works in a temporary directory and leaves the files in this folder unchanged. Keep Python assertions enabled.

| Command | Scope |
| --- | --- |
| `python -B replication/verify.py --proof-only` | NumPy and the standard library. Checks the two-EV example, the exact-tracking bounds, the continuous coverage certificates and the replay aggregates. |
| `python -B replication/verify.py --output runs/audit` | Also tests the finite samples, checks the paired bootstrap and small theoretical instances, and regenerates the empirical figures. |
| `python -B replication/verify.py --rebuild --workers 4 --output runs/rebuilt` | Starts without any stored synthetic inputs, fitted menus or covering allocations in the temporary results folders. Regenerates them and runs the checks above. The repair constraints and slot orders in the construction code specify how to recover the final witnesses. |

The published plots are `figures/fleets.pdf` and `figures/deadline.pdf` under the output directory. The opening comparison in Table II is `experiments/replay/workplace_openings.csv`. Other files under `certification/figures` show the fitted menus, controller budgets, opening cases and individual interventions. The separate nine-row `table_ii.csv` retains its original filename for reproducibility and reports full-day controller comparisons.

### Direct checks

Run these commands in the repository root. The first three need only the standard library.

```sh
python -B replication/paper_tables.py --out runs/table_ii_openings.csv
python -B replication/certification/theory/last_vehicle.py
python -B replication/experiments/replay/deadline.py
python -B replication/dispatch_figures.py --out runs/figures
```

The [table script](paper_tables.py) computes medians and maxima separately for the certified lower and upper bounds. It requires the two results to agree at the reported precision and verifies every 2% classification. The [last-vehicle enumeration](certification/theory/last_vehicle.py) constructs all 179,256 integer schedules on a small grid. It compares the common first allocations against the predicted interval intersection in 34,292 states, including 9,272 at equality. These checks illustrate the argument for real-valued rates.

## From a fleet to a frozen menu

[The generator](../src/common/benchmarks.py) uses seed 20261209, family index 0 or 1, 100 EVs, replicate 100 through 119, and a channel. Channel 0 draws the vehicle data and the initial request. Channel 1 draws training weights. Channel 20261212 draws the held-out weights. A separate pilot study used earlier replicate numbers. Those observations do not enter the forty-fleet results.

* Family A samples 3.7, 7.2, 11 and 22 kW with probabilities 0.25, 0.35, 0.25 and 0.15. The last connected slot is uniform on 3–10 with probability 0.4 and on 11–24 otherwise. Utilization is uniform on 12–35%, 35–70% or 70–92% with respective probabilities 0.25, 0.50 and 0.25.
* Family B has 25 EVs in each of four groups. The first stays for 5–7 slots at about half utilization. The other three stay for 16–25 slots, with 1.1–2.9 slots of charge, 1.1–2.9 slots of idle time, or 38–62% utilization. Ratings span 3.7–74 kW.
* Each request is uniform in the central 30% of the feasible initial interval before rounding. Demand and power use a grid of 0.0001 in unit-length slots. The generator cycles through Gaussian, early-heavy, late-heavy, duck, alternating and pulse weights. It maximizes weighted future power at the given initial total and rejects repeated plans.

[The fit](experiments/menus/run.py) uses 50 plans per state. It minimizes the largest score under a common first action. When this exceeds 2%, the generating actions give a matrix of cross-scores. The first pair maximizing the sum in both directions seeds the groups. Ties in assignment go to the second seed. The fit allows one reassignment and refit. The groups are nonempty in these fits. The code raises an error for an empty group. It then draws 450 distinct test plans per fleet.

The arrays in [results](experiments/menus/results) have one file per state. In each NPZ, `c`, `d`, `ends` and `p0` give the state. The integer `train` and `test` arrays include slot 0 and use 10,000 ticks per unit. `single` and `menu` store fitted powers in physical units. Row 0 of `test_errors` is the single minimax baseline. Remaining rows correspond to menu entries. The integer arrays under `results/certificates` use 10 billion ticks per unit. [The threshold audit](experiments/menus/certify.py) checks 50,400 decisions across the 18,000 test plans.

On A105 the initial pair served 46 training plans and 439 test plans. Reassigning by symmetric cross-scores gave a separate pair that served all 50 training plans. All validation counts retain the original pair. The auxiliary paired bootstrap resamples 20 whole fleets within each family with replacement, preserving paired outcomes over 20,000 draws with seed 20261212.

## Comparing exact tracking with 2% on the same fleet

Run `python -B replication/certification/exact_tracking.py` for this check alone. It reads the fleet inputs and their initial requests in [the released arrays](experiments/menus/results), validates every forced vector and compares the results with [the per-fleet table](certification/exact_tracking.csv). The first message is a fixed-length index.

* `p0_ticks` uses units of 0.0001. Ratings, demands and initial requests are restored to the integer grid of the generator before any comparison. Equal endpoints are feasible. Reading the binary representation of a stored float as an exact rational can change a boundary decision.
* For each cutoff `s` before the last departure, consider subsets `J` of slots 1 through `s`. Fill each EV greedily in the order `J`, slot zero, slots after `s`, then the rest. Interchange slot zero and the block after `s` for a second schedule. When their initial totals bracket the requested total, a convex combination meets the request. Both schedules attain the maximum energy on `J` and also on its union with slot zero and the block after `s`. Any exact realization must attain these two maxima for each EV. For an EV leaving by `s`, subtracting its two maxima fixes its initial power.
* The script counts distinct forced vectors for each cutoff. It uses the largest count on each fleet separately, selecting the earliest cutoff in a tie. It never adds counts across cutoffs. Call that count `incompatible_plans`. The column `exact_bit_lower_bound` is the ceiling of its base-two logarithm. It is a lower bound, and the true optimum might be larger.
* `entries_at_2pct` and `bits_at_2pct` are certified **minima** over the entire feasible plan set, read from [the coverage table](certification/continuum/cover.csv). Run `replication/verify.py --proof-only` for the underlying certificates. Sample coverage plays no part in these two columns.

The [finite horizon checks](certification/theory/horizon.py) use synthetic staircases on small grids. Their fleet sizes and deadlines differ from those in the paired 100-EV comparison.

## Checking all feasible plans at 2%

[The coverage table](certification/continuum/cover.csv) distinguishes `training_min`, `rounded_original_covers_all` and `universal_min`. The first is the minimum for the 50 training plans. The second tests the frozen fitted menu after restoring its sum on the integer grid. The last allows the entries to change to cover all plans.

1. [Single allocations](certification/independent_zero/verify_zero.py) are checked by enumerating all slot subsets for the eight fitted singletons and six final witnesses. The audit performs 234,881,024 comparisons. A112 and A117 require a second entry. A107 and A116 work with a different singleton.
2. [Pairs](certification/independent_pairs/verify_pairs.py) are checked against Proposition 2. Every slot belongs to neither set, one or both. The time and three cumulative counts suffice to compute the marginal changes in both individual ranks, the intersection rank and the union rank. The search tests all four choices of capacity sides and prunes using upper bounds on the remaining increases. A zero gap respects the band. For A106 the two searches restrict the first set to at most one or at least two of slots 1–3.
3. [Conflicting plans](certification/conflicts.py) independently verify the scalar inequality in Appendix E. A bit set at position zero denotes slot 1. The first 34 lines of [the check table](certification/conflicts.csv) give one incompatible pair per fleet requiring advice. The last three lines cover all pairs of the plans plotted for A106. Divide `delta_ticks` and `weight_ticks` by 10,000. The integer margin is 50 times the former less the latter, so a positive value excludes a common real allocation at 2%.
4. [The construction](certification/construct.py) uses stored cut assignments as search inputs. These stored constraints are one-sided. Assign each cut to a specific entry to enforce R(J) ≤ U(J) for that entry. The LP minimizes total absolute change at tolerance 0.019999 for pairs and 0.0199999 for the three-entry menu. A106 duplicates the first fitted entry and uses eleven cuts. Independent verification uses 0.02 in every case. The independent checks use the final actions, the fleet data and exact arithmetic. [The selection analysis](certification/selection.py) uses the unchanged fitted menus. For each fleet it picks the member with the most test passes for the fixed-member benchmark.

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

## Full-day controller experiments

[The nine-row controller table](experiments/replay/table_ii.csv) uses 20 dates, each with three demand or capacity scenarios and three ways to select the reference. The 180 replays include the same days multiple times. We do not treat them as independent days. All policies in a row track the same reference. The external signal is a test input. Observed meter totals and currents estimate energy delivered in the overlap with 07:00–21:00 local time. This in-window energy serves as the request for the measured-demand scenario. The dispatcher knows the sessions with positive overlap in the current half hour, including partial arrivals, and their individual deadlines and demands. Later sessions are hidden from the dispatcher during replay. Of 1,396 sessions, 808 overlap the first slot. Of these 808 sessions, 303 begin strictly after 07:00. The other 588 sessions in the data start at or after 07:30. This slot model assumes information on arrivals within the current half hour at dispatch time.

The stress scenarios multiply each energy demand by 2.5 or reduce all port limits by half. We then cap demand at 95% of each session’s deliverable energy. The cap binds in 537 and 418 sessions, respectively. Each scenario has its own reference optimization. Comparisons across controllers hold the transformed data fixed.

### Selection of a feasible plan

The base, peak and ramp selections first minimize the sum of absolute deviations from the scaled external signal. Base uses the returned solution, Peak then minimizes the largest absolute deviation, and Ramp instead minimizes the largest absolute difference between adjacent reference powers. All three LPs can still have ties. The solver, input ordering and tolerances in the released code specify the solutions tested.

[Daily errors](experiments/replay/reference_days.csv) and [unrounded means](experiments/replay/reference_choice.json) use percentages. Online divides by total prorated capacity in each slot, including connected EVs that have already finished. Site uses all 52 port ratings in that scenario. Each entry in the table averages daily maxima or counts days whose maximum is at most 2%. Slots with no capacity have zero power and zero error. Every daily value behind a mean printed as 0.00 is below 0.0000001%.

Both LLF columns in this table use no index. LLF ranks the current vehicles by the full-slot energy laxity specified in [the algorithm description](../docs/ALGORITHM_SPEC.md). LLF* instead uses the sum of the session’s prorated limits from now to departure, minus its outstanding demand. Both enforce the exact same prorated physical bounds. A4C and the portfolio use LLF as their default and three bits per active half hour. Their selection LPs minimize online errors even when assessing site errors.

The [sensitivity results](experiments/replay/slack.csv) add two more zero-index controls alongside LLF*. Uniform gives each EV the same fraction of its margin. Level equalizes next-slot energy slack subject to each EV’s bounds. Over 180 replays LLF, LLF*, Level and Uniform exceed the online target in 35, 31, 32 and 180 cases. With Ramp under either stress, LLF* and Level meet both targets on all 20 dates. As a separate robustness test, the two columns beginning with `fixed_prorated_` reoptimize each secondary objective subject to the original Base first request. Under either stress, LLF* also meets both bands on all twenty dates with the Ramp solution in this restricted problem. At the measured-demand Base opening requests, LLF* and Level each cover all feasible alternatives at 2% on seven days. The [implementation](experiments/replay/slack.py) never uses a later request or another session's future arrival in making these assignments.

### Comparing three plans on the same date

For each date and scenario, at least one of the three plans allowed LLF to meet the online target. LLF met the target on all three on 13 of 20 days with measured demand, 10 with high demand and 9 with lower port ratings. These counts compare the three computed plans in hindsight. They do not quantify coverage of all minimizers.

Run the following in the root of the `tsg-v1.4` download or the current repository. The [daily table](experiments/replay/reference_days.csv) records percentages. The minimum tests success on at least one plan, the maximum on all three.

```python
import csv
from collections import defaultdict
from pathlib import Path

daily = defaultdict(dict)
path = Path("replication/experiments/replay/reference_days.csv")
with path.open(encoding="utf-8", newline="") as stream:
    for row in csv.DictReader(stream):
        key = (row["regime"], int(row["day"]))
        plan = row["reference"]
        assert plan not in daily[key]
        daily[key][plan] = float(row["llf_online_pct"])

assert len(daily) == 60
for scenario in ("Nominal", "Stress-2.5x", "Stress-Derate50"):
    groups = [daily[scenario, day] for day in range(1, 21)]
    assert all(set(g) == {"published", "peak", "ramp"} for g in groups)
    one = sum(min(g.values()) <= 2.0 for g in groups)
    all_three = sum(max(g.values()) <= 2.0 for g in groups)
    print(scenario, one, all_three)
```

The plans can have different first requests. To repeat the comparison after fixing the Base opening power, use [opening.csv](experiments/replay/opening.csv) and `fixed_online_pct` in place of `reference_days.csv` and `llf_online_pct`. The counts for at least one plan become 20, 20 and 19. The counts for all three become 12, 10 and 10.

### Comparing controllers on the same plan

The three scenarios and three plan choices reuse the same 20 dates. To compare controllers, hold the date, scenario and plan fixed. Of these 180 replays, LLF met the 2% online target in 145. Both three-bit controllers passed those 145. A4C passed 13 more and the portfolio 17 more. Against LLF* each missed two replays that LLF* passed. The sets of two differ between controllers.

Use this check in the root of the `tsg-v1.4` download or the current repository. It joins the full-day results by key before comparing pass sets. The [loss events](experiments/replay/losses.csv) address a separate question about changing just one decision from an LLF state.

```python
import csv
from decimal import Decimal
from pathlib import Path

root = Path("replication/experiments/replay")

def read_results(name):
    results = {}
    with (root / name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["regime"], int(row["day"]), row["reference"])
            assert key not in results
            results[key] = row
    return results

def passing(rows, method):
    field = method + "_online_pct"
    return {key for key, row in rows.items() if Decimal(row[field]) <= 2}

days = read_results("reference_days.csv")
slack = read_results("slack.csv")
assert len(days) == 180 and days.keys() == slack.keys()
llf = passing(days, "llf")
prorated = passing(slack, "prorated")
assert (len(llf), len(prorated)) == (145, 149)
for method in ("a4c", "portfolio"):
    ok = passing(days, method)
    print(method, len(ok & llf), len(ok - llf), len(llf - ok),
          len(ok - prorated), len(prorated - ok))
```

| Controller | Passed with LLF | Additional vs. LLF | Lost vs. LLF | Additional vs. LLF* | Lost vs. LLF* |
| --- | ---: | ---: | ---: | ---: | ---: |
| A4C | 145 | 13 | 0 | 11 | 2 |
| Portfolio | 145 | 17 | 0 | 15 | 2 |

Passing a threshold and reducing the mean peak error can give different rankings. With the Base plan under either stress, A4C passed the online target on two more dates than LLF but had a higher mean daily peak error. See [the nine-row controller table](experiments/replay/table_ii.csv).

## Opening requests and the timing of a message

Table II compares three ways of setting the opening power at measured demand. Each uses the same 20 dates. In all three rows the dispatcher may choose a different allocation for each date. The [first two numerical columns](experiments/replay/workplace_openings.csv) are the median and maximum over the dates of the least online tolerance admitting one allocation for every feasible profile at that opening. The last two columns fix the tolerance at 2%. The alternatives either include all such profiles or only those attaining the minimum total absolute deviation from the shared target.

For the [test signals](../data_provenance/DATA_PROVENANCE.md) we average consecutive quarter-hour values to obtain a German half-hour shape. We pair the workdays and the selected shapes in order, aligning 07:00–21:00 by local clock time. A common multiplier makes the target energy equal to the total session demand that day. The shape is an independent input to a tracking experiment. It does not represent contemporaneous local load or a historical dispatch order.

### All plans with the same opening request

[The opening test](experiments/replay/coverage.csv) uses measured demands and base requests, one per date. The other rows in that file repeat the test at the initial power of each alternative reference. Fix all session windows, energy demands and limits for this calculation. The alternatives to be covered include **every physical aggregate plan** at that opening power, regardless of fit to the external signal. [The calculation](experiments/replay/opening.py) uses kWh in each half hour. Values in kW are twice the corresponding slot energies.

For a future slot set J, let c_i(J) be the sum of the prorated energy limits of EV i on J. Clip d_i minus c_i(J) to the interval of feasible initial draws to obtain h_i. Later arrivals have zero initial draw and zero threshold. For an initial allocation a the two sides of the free rank, less the rank after fixing a, are

- the sum over vehicles of max(a_i − h_i, 0)
- the sum over vehicles of max(h_i − a_i, 0).

The positive part of d_i minus c_i(J) is at least the physical lower bound, since J is a subset of the future slots. The upper clipping accounts for the capacity of slot zero. These identities follow by expanding the two minima for each row. Take the smaller sum, then subtract the tolerance times the smaller of the online energy limits in J and its complement. A positive value means some feasible plan fails the cut for a.

We process the slots in order. For each number of slots chosen so far, accumulate the two sums at vehicle departures, running the recursion once for the capacity penalty on J and again for its complement. For each vehicle present in the first slot, all future slots before its departure slot have a full rating. Its last slot is prorated and scored separately. Dominance is valid because any suffix adds identical future increments to states with the same count. Maximizing the smaller score finds a separating cut. Adding these cuts to a linear program finds the minimum worst-case tolerance among single allocations.

The LP proposes a solution. Its first sum is restored in integer units using the exact binary inputs. A final integer separation test bounds the tolerance above. For a lower bound, round the LP multipliers to nonnegative integers. The coefficient of each positive-part term can be reduced to any value between zero and the weight of its cut, yielding a valid linear inequality. Minimize the resulting first-allocation cost by filling the least expensive margins first. The two bounds in the CSV differ by less than one millionth of a percentage point.

On September 9, the initial request of 157.31 kW admits incompatible plans maximizing energy in slots 1 and 20–22, respectively, with slot 0 starting at 07:00. Apply the inequality of Appendix E to these two windows. For a matching upper bound we fit one entry to cuts that include at least one slot starting from 07:30 to 11:30, and another to the remaining cuts. We then enumerate **all** strictly violated cuts for each entry using suffix bounds. We apply the full joint condition to all pairs of these cuts. The validity of this verification does not depend on the split used to find the entries.

### Restricting the alternatives to equal primary cost

The [restricted-set check](experiments/replay/same_objective.py) covers all primary minimizers with the same opening request on the fourth measured-demand day, September 9. For other dates a single entry already covers the larger physical set at each Base request.

For a fixed total demand and signal, minimizing absolute deviation is equivalent to minimizing total shortfall below the signal. The code constructs a feasible schedule at the given opening power in exact integer units, bounding that shortfall by 158.055 kWh. Every primary minimizer must therefore request at least 114.844 kWh on the set S of slots starting at 17:30 or later. The calculation uses the unrounded quantities in the [bound record](experiments/replay/same_objective.json).

For one of the entries only 128 cuts fail over the physical set. Each takes the form J = {t} ∪ K with t before noon and K inside S. Use P(t) ≤ D({0,t} ∪ S) − p₀ − 114.844 and P(K) ≤ R(K). The sum is below the cut threshold in every case. Replacing the unrestricted family with its primary minimizers is a different requirement. This certificate makes no assertion that arbitrary future requests or a different opening decision admit the same allocation.

### Preserving a feasible continuation

[Opening checks](experiments/replay/opening.csv) hold the initial request at the base value, including when optimizing the peak and ramp objectives. In every case the same initial LLF allocation admits an exact continuation for the individual reference under consideration. The continuations can differ. The fixed columns report the actual daily error when LLF also controls the rest of the day under that selection.

[Loss times](experiments/replay/losses.csv) use the original three selections without fixing the initial request. The dispatcher sees current data. The aggregator knows future arrivals and the plan. For each LLF failure the [diagnostic](experiments/replay/continuation.py) fixes ever longer prefixes of individual allocations. After each prefix it minimizes the largest relative error to the end of the day, also accounting for observed errors. The conditions of feasibility are nested. The first prefix for which this minimum exceeds 2% ends at slot `loss`. The first actual violation is at `miss`. LLF projects the requested power onto the attainable interval, so a failure must become unavoidable before a violation is observed.

The columns ending in `_pct` are percentages. The `before` and `after` values bracket the decisive assignment. Keeping its total power and reoptimizing that slot and the future gives `fixed_sum`. The A4C and portfolio columns replace just that allocation at the same LLF state by the corresponding three-bit decision. Both use their usual online score. The proportional check gives each vehicle the same fraction of its remaining margin. All three are followed by unrestricted optimal schedules. These tests assess the existence of a continuation. The controller table runs each rule from the start on its own states.

### A bit before the requests diverge

[Figure 3](experiments/replay/evening.json) uses the 14th measured-demand day, September 30. The set under study consists of all feasible plans with the same aggregate prefix as Ramp through the slot starting at 18:00. The prefix, including the 18:00 request, is fixed. The individual allocations in the prefix can vary. The remaining signal exceeds every available slot capacity, and the total energy is fixed. Thus all these alternatives have equal primary cost. Their maximum ramps need not match.

The [calculation](experiments/replay/evening.py) uses half-hour energies in kWh. Let t and u denote 18:00 and 18:30, and let S start at 19:00. Only one EV can draw in S. For every such plan the requested energy E in S satisfies

- E ≥ 34.519059 − D({t,u}) = 1.600651
- E ≤ D({t} ∪ S) − 22.307425 = 5.675021.

The figures are rounded. The first total is the energy due from 18:00 onward. The second subtrahend is the energy requested in slot t. The bounds use the original EV demands and are attained in full-horizon LPs without fixing any individual allocation.

Both rules tracked Ramp identically before t. Given that prefix, the observed portfolio and LLF actions in slot t leave the last EV owing 4.928651 and 5.675021 kWh, respectively. With r remaining, the EV must take r − E in slot u. All other EVs must finish by 19:00 and no new EVs arrive. The feasible intervals [r − 3.328, r] overlap and their union is the entire range of E. Selecting just one of these two actions at 18:00 suffices. At 18:30 the request determines the last EV’s share after finishing the others, and from 19:00 that EV takes the entire request. This two-entry menu is separate from the three-bit comparisons in the controller table.

If there is no distinguishing information through t, the last EV owes the same amount under both extreme plans. It can receive at most 3.328 kWh more in u in one plan than the other. The plans differ by 4.074370 kWh in S. At 2% the combined allowance over S is only 0.251745 kWh. This proves necessity even if the common prefix allocations are allowed to differ from those used in the example. The joint LP independently gives a minimum tolerance of 5.92958% when those allocations must coincide through t and zero when they must coincide only through 17:30. With the site denominator, LLF can shift any deficit in u to later slots. That deficit is at most 0.746371 kWh against 3.46112 kWh per slot.

The example was identified by examining the replays. The argument establishes a lower bound for this family. Its prevalence in other fleets is unknown. The tests additionally construct both extreme splits of the last two active slots for each of 103 energy values, including the two overlap endpoints. The interval proof covers the continuum between tests.

### Critical tolerances without an index

The [independent check](experiments/replay/deadline.py) works in rational arithmetic on [the exact endpoint record](experiments/replay/evening_exact.json). Call the endpoint energies after 19:00 L and H, the last EV's limit in the 18:30 slot c, and the gap g = H − L − c. The two plans can differ by at most c in what the last EV receives at 18:30 after a common history. The remaining gap must be absorbed by the errors of the two schedules on each side of the split.

* Online capacity totals W = 6.293618 kWh from 19:00 onward, less than the capacity available at 18:30. The threshold is g/(2W), or about 5.92958%.
* Site capacity is F = 52c kWh per slot. The single 18:30 slot now gives the smaller allowance. The threshold is g/(2F), or about 0.21564%.

At 18:00 average the two feasible allocations. This leaves r = (L + c + H)/2 kWh for the last EV. At 18:30 subtract the current request from the remaining total to get E. Clip E to [r − c, r] to get E′. Give the last EV r − E′ now. Spread E′ − E over the two subsequent nonempty slots in proportion to their capacities, as each request arrives. The correction remains feasible even when the requested profile has a zero or a saturated slot. The script checks all ten distinct vertices of the three regions where these expressions are affine. The construction attains both lower bounds.

With the same 18:00 prefix, Ramp already attains its maximum change of 23.392883 kW in the next step, at E = L. Increasing the late energy by x kWh lowers the 18:30 power by 2x kW and makes that step strictly larger. A public minimum-ramp tie-break therefore removes the ambiguity within this family. The two illustrated plans minimize the primary deviation objective. Only one of them also minimizes the largest ramp.

For an independent numerical cross-check use `python -B replication/experiments/replay/deadline.py --source PATH`. The LP shares all EV charging decisions through either 17:30 or 18:00, allowing deviations within the band even in the common history after the initial request. It optimizes the remaining decisions separately for the two extreme plans. Its minima are zero through 17:30 and agree with the two fractions above through 18:00.

### Exact checks for the opening and evening examples

At the September 9 opening, [an independent enumeration](experiments/replay/all_subsets.py) evaluates both inequalities for every one of the 134,217,728 subsets per entry. It batches masks by the number of selected early slots and uses exact integer comparisons throughout. It compares every failed set and its excess with the original search. The 128 and 2,414 failed sets give 308,992 joint tests.

For September 30, [the rational calculation](experiments/replay/evening_exact.py) explains why the two endpoints in Fig. 3 are exact despite the rounded labels. Let D(J) be the maximum energy in a set of slots. A vehicle contributes the smaller of its demand and the sum of its energy limits on J. In the notation of Section VII-E let V and R be the values of D from 17:30 and 18:00 onward, respectively. Let L be its value on the two slots starting at 18:00 and 18:30.

1. Every plan falls short of the signal in total by at least the signal energy from 17:30 onward minus V. Here total shortfall means the sum of all positive shortfalls. Daily demand equals the signal integral, so the minimum possible total absolute deviation is at least twice that amount. The reconstructed plan attains the bound. Every primary minimizer must deliver V from 17:30 onward.
2. It follows that at least z = V − R must be delivered in the 17:30 slot. If adjacent slot energies differ by at most m, the next two must sum to at least 2z − 3m, while their sum cannot exceed L. Ramp attains m = (2z − L)/3. The corresponding power step in kW is twice m in kWh.
3. The 18:00 suffix attains R. Each EV must therefore still need exactly its own contribution to R, whatever the individual allocations before 18:00. At 18:00 the portfolio charges the last EV at its limit. LLF charges every other EV at its limit. These two choices realize both extremes of the residual demand of the last EV. The two intervals in Fig. 3 have strictly positive overlap. The online obstruction exceeds the combined allowance by about 0.495 kWh.

The [aggregate certificate](experiments/replay/evening_exact.json) contains exact fractions. Without session data, the default check verifies these identities and their agreement with the original replay. With the processed inputs, the calculation represents the stored binary inputs exactly and normalizes the signal in rational arithmetic. It takes the active constraints identified by HiGHS, solves that linear system over the rationals, and checks the full primal schedule, both lower bounds, the LLF allocation, the recorded portfolio choice and both endpoint continuations. Floating-point tolerances identify the solver output and compare it with the reconstructed plan. The feasibility and optimality checks themselves use fractions.

Run from the repository root. Only the last two commands require the processed inputs described below.

```sh
python -B replication/experiments/replay/evening_exact.py
python -B replication/experiments/replay/evening_exact.py --source PATH
python -B replication/experiments/replay/all_subsets.py --source PATH
```

### Reproduction from processed data

To audit the aggregates without session data, run `python -B replication/experiments/replay/check_openings.py` or the full audit above. To rebuild the day-level inputs, use the processed days from **Workday replay**. From the repository root, replace PATH with the source folder. Use a new output directory for each run.

```sh
python -B replication/experiments/replay/continuation.py --source PATH --out runs/operating_days
python -B replication/experiments/replay/opening.py --source PATH --out runs/operating_days/coverage.csv
python -B replication/experiments/replay/reference_choice.py . --source PATH --out runs/operating_days/means.json --daily runs/operating_days/reference_days.csv
python -B replication/experiments/replay/workday_checks.py . --daily runs/operating_days/reference_days.csv --summary runs/operating_days/means.json
python -B replication/experiments/replay/slack.py --source PATH --out runs/operating_days/slack.csv
python -B replication/experiments/replay/evening.py --source PATH --out runs/operating_days/evening.json
python -B replication/experiments/replay/same_objective.py --source PATH --out runs/operating_days/same_objective.json
python -B replication/experiments/replay/check_openings.py --compare runs/operating_days
python -B replication/experiments/replay/small_cases.py --source PATH
```

The final command compares the separation test with exhaustive enumeration on 320 small fleets and explicitly solves both schedules with a common opening allocation for September 9. Without `--source` it runs just the small cases. Access to session records is required for EV-level reconstruction. No individual record or credential is included here.

[Base-only statistics](experiments/replay/table.csv), [the first change from LLF](experiments/replay/workday_checks.py) and [a two-slot calculation](experiments/replay/last_two_slots.py) retain additional diagnostics on intervention timing. The `first` policy uses the first nonzero A4C index once before returning to LLF. This time can differ from `loss`. On September 6 under high demand the first change at 15:00 preserves 14.63 kW more available power in the next slot. The request exceeds LLF's limit by 8.76 kW. The [slot totals](experiments/replay/slots.csv) also show how a late 4.4 kW shortfall can reach 57.4% of online capacity on September 11.

### Timing

Run `python -B replication/experiments/replay/timing.py --source PATH` from the repository root. The script checks the 40 fleet certificates three times using saved singleton bounds. It then times three runs of the replays with the order of controllers alternating. The reported time for the certificate check includes Python startup. It excludes search for a cover, sample training and regeneration of the singleton bounds. The dispatcher benchmark includes candidate generation, scoring LPs and updating the schedule. It excludes loading the data and selecting the reference plan. For each controller, divide the total over all 180 replays by 4,950 active slots and take the median of the three averages. On the test system (Intel Core i5-14600KF) the medians were 6.3 s for the certificate check and 4.2 and 4.3 ms per active slot for A4C and the portfolio. Timing varies with machine and load.
