# How Much Future Information Does an EV Fleet Need for Its First Dispatch?

**Yi Jiang and Boling Wang** · [Reproducible version tsg-v1.3](https://github.com/Radical0007/first-action-advice-complexity/tree/tsg-v1.3) · [Download code and data](https://github.com/Radical0007/first-action-advice-complexity/archive/refs/tags/tsg-v1.3.zip)

Two vehicles can share one unit of power now. Depending on the future requests, the only feasible split can be 1–0, 0–1 or ½–½. The [worked example](certificates/example1/example1_certificate.json) gives the three plans.

We count one message sent before the first dispatch. The initial request and every EV's energy demand must be met exactly. All EVs are present at the start of the theoretical model and can vary their power continuously until departure.

Two worst-case rates describe exact tracking. The first tends to 1.585 bits per vehicle as fleet size grows with no cap on the horizon. The second tends to one bit per future slot as the horizon grows with no cap on fleet size. With a positive tolerance relative to the capacity still online, the message length stays bounded as both grow.

## The same 40 fleets at two tolerances

Each synthetic fleet has 100 EVs, one initial request and up to 24 future slots. Exact tracking requires **at least six bits on each fleet**. At 2% tolerance, **39 fleets need at most one bit**. On A106, exact tracking requires at least 14 bits and the minimum at 2% is two bits. The [paired results](replication/certification/exact_tracking.csv) distinguish lower bounds from certified minima.

## Three questions at 2% tolerance

| Question | Result | Evidence |
| --- | --- | --- |
| What is the minimum to serve **every feasible plan**, allowing the entries to change? | 6 fleets need zero bits, 33 need one, 1 needs two | [Per-fleet minima](replication/certification/continuum/cover.csv) |
| How often do the menus fitted on 50 plans serve a new plan on the same fleet? | 17,936 of 18,000 plans. A single member chosen in hindsight serves 14,449. | [Selection counts](replication/certification/selection.csv) |
| Does passing all 450 held-out tests imply universal coverage? | 33 fitted menus passed every test. Only 27 of those covered every feasible plan. | [Exact checks](replication/certification/independent_pairs/results.json) |

The [replication guide](replication/README.md) explains how to read the arrays, reconstruct the witnesses, and repeat the workplace replays.

## A workplace example

Two plans for the same day have identical power requests through 18:00. Both minimize total deviation from the external signal. Only one vehicle remains after 19:00. The two plans ask it to draw 1.60 and 5.68 kWh from then on. Its charger can supply only 3.33 kWh between 18:30 and 19:00.

At 2% of the online capacity a message must distinguish these futures by 18:00. [Two possible allocations](replication/README.md#a-bit-before-the-requests-diverge) suffice to cover every feasible plan sharing this prefix, even for exact tracking. The same example needs no message at 2% of the installed site capacity.

At the 07:00 requests of the base plans on 20 days with measured demands, the LLF first allocation allowed exact continuation of every selected plan. With a 2% online band it covered all physically feasible alternatives at that first power on five days. A single optimized allocation covered them on 19 days. The remaining day required exactly one bit. Restricting alternatives to plans with minimum total deviation made a single allocation sufficient on that date. This comparison holds all session windows and demands fixed.

On every date in each scenario, at least one of the three plans let LLF meet the 2% online target. On how many dates did LLF meet it for all three? The [paired comparison](replication/README.md#comparing-three-plans-on-the-same-date) gives 13, 10 and 9 days for measured demand, high demand and reduced ratings, respectively.

In these replays the depot knew all sessions overlapping the current half hour. Only the aggregator knew later arrivals and requests. Of the 180 replays, LLF met the online target in 145. A4C and the portfolio passed all 145 and added 13 and 17, respectively. Each missed two replays where LLF* succeeded. The [controller comparison](replication/README.md#comparing-controllers-on-the-same-plan) pairs each result with the same date, scenario and plan.

LLF missed the online target in 35 replays. In 29 of those cases reallocating the same total power at the decisive slot could have preserved a feasible continuation. Under both stresses LLF met the site target on all 20 ramp-minimized plans. Prorating laxity by the available charging time also let LLF meet the online target every day with those references. The [workday methods](replication/README.md#opening-allocations-and-irreversible-losses) explain the two denominators, plan selection and timing.

## Verify the experiments

Use Python 3.11. Run these commands in the repository root.

```sh
python -m pip install -r requirements.txt
python -B replication/verify.py --output runs/audit
```

The audit runs offline after installation. It checks the example, the lower and upper bounds on all 40 fleets, the frozen menus on 18,000 held-out plans and the workday statistics. It also redraws Figs. 2 and 3 from the archived observations. All computations run in a temporary copy. The output option saves the two figures and audit records under `runs/audit`.

For the integer checks and workday analysis alone, install NumPy 1.26.3 and run `python -B replication/verify.py --proof-only`. To regenerate the synthetic fleets from their seeds, use `python -B replication/verify.py --rebuild --workers 4`.

## Find a result

| In the article | What to inspect | Where to start |
| --- | --- | --- |
| Example 1 and Table I | Three incompatible first allocations | [Exact example audit](src/exact_certificates/example1/audit_example1.py) |
| Sections III–V and Fig. 1 | Priority rule, rounding, staircase and separation checks on small instances | [Rational checks](replication/certification/theory/check.py) · [Horizon tests](replication/certification/theory/horizon.py) |
| Section VI and Algorithm 1 | Four classes, LLF defaults, tie handling and scoring | [Controller specification](docs/ALGORITHM_SPEC.md) · [Implementation](src/fleet_and_dispatch/exp5b_anchored_controller/anchored.py) |
| Section VII-A and Appendix E | Exact-tracking lower bounds for the same initial requests | [Reconstruction](replication/certification/exact_tracking.py) · [Paired results](replication/certification/exact_tracking.csv) |
| Section VII-A and Appendix E | Minimum size at 2% over the continuous plan set on each fleet | [40 results](replication/certification/continuum/cover.csv) · [37 conflicts](replication/certification/conflicts.csv) |
| Fig. 2(a) | Three plans on fleet A106 and the cuts that force three choices | [Plans and masks](replication/certification/continuum/three_plans.json) · [Arithmetic](replication/certification/conflicts.py) |
| Fig. 2(b) and Section VII-B | Comparing a fixed member with selection by plan | [Counts by fleet](replication/certification/selection.csv) · [Selection and plots](replication/certification/selection.py) |
| Section VII-B | State-based menus at each bit budget | [Fitted policies and benchmarks](replication/experiments/menus) · [Coverage](replication/experiments/menus/results/budget.csv) |
| Section VII-C and Appendix E | Coverage at each initial request with known sessions | [Opening tolerance bounds](replication/experiments/replay/coverage.csv) · [Integer checks](replication/experiments/replay/opening.py) · [All subsets](replication/experiments/replay/all_subsets.py) · [Minimum-deviation plans](replication/experiments/replay/same_objective.py) |
| Table II | Same dates and controllers, three choices of reference | [Nine rows](replication/experiments/replay/table_ii.csv) · [Daily errors](replication/experiments/replay/reference_days.csv) · [Prorated LLF and other controls](replication/experiments/replay/slack.csv) |
| Section VII-D | Repeated dispatch and the first irreversible loss of feasibility | [Events](replication/experiments/replay/losses.csv) · [Continuation tests](replication/experiments/replay/continuation.py) · [Aggregate audit](replication/experiments/replay/check_openings.py) |
| Section VII-E and Fig. 3 | One bit by 18:00 on September 30 | [Intervals](replication/experiments/replay/evening.json) · [Replay](replication/experiments/replay/evening.py) · [Rational check](replication/experiments/replay/evening_exact.py) |

## Data and attribution

The synthetic experiment is self-contained. The workday audit starts from aggregate half-hour results. To reconstruct the dispatch decisions from the underlying sessions, follow the [data guide](data_provenance/DATA_PROVENANCE.md) and [replay instructions](replication/README.md#workday-replay). Session records and credentials stay with the data user.

The [BibTeX entry](CITATION.bib) identifies the manuscript. The [MIT license](LICENSE) covers the authors’ code and documentation. ACN-Data and the OPSD and ENTSO-E series retain their own terms.

## Archive

The [earlier benchmark index](ARCHIVE.md) documents the original technical report and its separate replication suite. The tagged download above contains the files needed for the current article.
