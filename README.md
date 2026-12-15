# How Much Future Information Does an EV Fleet Need for Its First Dispatch?

**Yi Jiang and Boling Wang** · [Reproducible version tsg-v1.4](https://github.com/Radical0007/first-action-advice-complexity/tree/tsg-v1.4) · [Download code and data](https://github.com/Radical0007/first-action-advice-complexity/archive/refs/tags/tsg-v1.4.zip)

Two vehicles can share one unit of power now. Depending on the future requests, the only feasible split can be 1–0, 0–1 or ½–½. The [worked example](certificates/example1/example1_certificate.json) gives the three plans.

We count one message sent before the first dispatch. The initial request and every EV's energy demand must be met exactly. All EVs are present at the start of the theoretical model and can vary their power continuously until departure.

Two worst-case rates describe exact tracking. The first tends to 1.585 bits per vehicle as fleet size grows with no cap on the horizon. The second tends to one bit per future slot as the horizon grows with no cap on fleet size. With a positive tolerance relative to the capacity still online, the message length stays bounded as both grow.

## Reproduce the paper

Use Python 3.11. The full audit starts in a temporary copy and writes figures, tables and certificates to the output directory.

```sh
python -m pip install -r requirements.txt
python -B replication/verify.py --output runs/audit
```

After installation this runs offline. The [replication guide](replication/README.md) also gives the procedure for reconstruction from session data. For a quick look at the numbers, the following two scripts use the Python standard library alone.

```sh
python -B replication/paper_tables.py
python -B replication/experiments/replay/deadline.py
```

Use `python -B replication/verify.py --proof-only` for the certificate and workday checks with NumPy. To regenerate the 40 synthetic fleets and refit their menus, use `python -B replication/verify.py --rebuild --workers 4`.

| Paper | Question | Implementation and evidence |
| --- | --- | --- |
| Table I | Can three plans force different allocations on just two EVs? | [Example 1](src/exact_certificates/example1/audit_example1.py) |
| Sections III–V, Fig. 1 | How do the two exact rates and the tolerance bound arise? | [Small rational cases](replication/certification/theory/check.py) · [Horizon enumeration](replication/certification/theory/horizon.py) |
| Section VI | When do two entries suffice? | [Pair test](replication/certification/independent_pairs/verify_pairs.py) · [One remaining EV](replication/certification/theory/last_vehicle.py) |
| Section VII-A, Fig. 2(a) | How much does a 2% tolerance save? | [Exact lower bounds](replication/certification/exact_tracking.csv) · [Minima at 2%](replication/certification/continuum/cover.csv) |
| Fig. 2(b), Appendix E | Why are two entries insufficient on A106? | [Three plans](replication/certification/continuum/three_plans.json) · [Cut inequalities](replication/certification/conflicts.py) |
| Section VII-B | What do the fitted menus miss? | [Fitting](replication/experiments/menus/run.py) · [Training](replication/experiments/menus/results/certificates.csv) · [Held-out plans](replication/certification/selection.csv) · [Full coverage tests](replication/certification/independent_pairs/results.json) |
| Section VII-C, Table II | When can the depot start without a message? | [Opening table](replication/experiments/replay/workplace_openings.csv) · [All opening requests](replication/experiments/replay/coverage.csv) · [Minimum-deviation plans](replication/experiments/replay/same_objective.py) |
| Section VII-D, Fig. 3, Appendix F | How late can a message arrive? | [Two plans](replication/experiments/replay/evening.json) · [Exact reconstruction](replication/experiments/replay/evening_exact.py) · [Critical tolerances](replication/experiments/replay/deadline.py) |
| Figs. 2–3 and Table II | How do I reproduce the plots and table? | [Figures](replication/dispatch_figures.py) · [Table and sample counts](replication/paper_tables.py) |

## Forty fleets at two tolerances

The comparisons hold the fleet and the first request fixed. Each fleet has 100 EVs and up to 24 future slots. Exact tracking requires at least six bits on every fleet. At 2% of connected capacity the certified minima are zero bits on six fleets, one on 33 fleets and two on A106.

There are two different counts of 33. Of the menus fitted to 50 training plans, 33 passed all 450 held-out tests on their fleet, including some on fleets that need no message. Only 29 of those 33 fleets have a minimum of exactly one bit. Full coverage held for 27 fitted menus. Replacing the allocations repaired all six menus that passed every test but missed a feasible plan. A106 passed 449 tests, yet three entries are necessary.

## A workplace example

Charging sessions come from ACN-Data at the Jet Propulsion Laboratory. The power requests are constructed. Each row of Table II uses the same 20 workdays with measured demand. We hold all session windows and energy demands fixed, and allow a different first allocation on each date and at each opening request.

* At the Base opening, the least-laxity-first (LLF) allocation left an exact continuation for Base on every day. At 2% tolerance it preserved every feasible plan with that opening on five days. A single optimized allocation per day did so on 19. On September 9 one bit was necessary at 157.31 kW until the alternatives were restricted to minimum-deviation plans.
* On September 30 two plans with the same minimum total deviation have identical requests through the slot starting at 18:00. From 19:00 on, the last EV must draw either 1.601 or 5.675 kWh. Its limit between 18:30 and 19:00 is 3.328 kWh. At 2% of online capacity, one bit by 18:00 is necessary and sufficient for all feasible plans sharing this prefix.
* The [exact calculation](replication/README.md#critical-tolerances-without-an-index) gives the least tolerance for dispensing with the bit. It is about 5.93% of online capacity or 0.216% of the 52-port site rating. Knowing that the aggregator also minimizes the largest ramp fixes the late energy at its lower endpoint.

## Additional controller comparisons

These experiments count repeated interventions over entire days. They use a different information pattern from the opening tests. At each step the dispatcher knows current sessions, including arrivals in that slot. Only the aggregator knows future arrivals and requests. For each plan the three-bit controllers compare candidates on their own trajectories. See the [rule definitions](docs/ALGORITHM_SPEC.md), [implementation](src/fleet_and_dispatch/exp5b_anchored_controller/anchored.py) and [daily results](replication/experiments/replay/reference_days.csv).

Across 180 paired replays on the same 20 dates, LLF met the online target in 145. A4C and the portfolio retained those successes and added 13 and 17, respectively. Each missed two replays where LLF with prorated laxity succeeded. With the Base plan under either stress, A4C increased the mean daily peak error. With the ramp-minimizing plan under either stress, LLF with prorated laxity met both targets on every day. The [controller comparison](replication/README.md#comparing-controllers-on-the-same-plan) retains both capacity conventions, all three plan choices, all scenarios and the paired exceptions.

## Data and attribution

The synthetic experiment is self-contained. The workday audit starts from aggregate half-hour results. To reconstruct the dispatch decisions from the underlying sessions, follow the [data guide](data_provenance/DATA_PROVENANCE.md) and [replay instructions](replication/README.md#workday-replay). Session records and credentials stay with the data user.

The [BibTeX entry](CITATION.bib) identifies the manuscript. The [MIT license](LICENSE) covers the authors’ code and documentation. ACN-Data and the OPSD and ENTSO-E series retain their own terms.

## Archive

The [earlier benchmark index](ARCHIVE.md) documents the original technical report and its separate replication suite. The tagged download above contains the files needed for the current article.
