# How Much Future Information Does an EV Fleet Need for Its First Dispatch?

**Yi Jiang and Boling Wang** · [Reproducible version tsg-v1.1](https://github.com/Radical0007/first-action-advice-complexity/tree/tsg-v1.1) · [Download code and data](https://github.com/Radical0007/first-action-advice-complexity/archive/refs/tags/tsg-v1.1.zip)

Two vehicles can share one unit of power now. Depending on the future requests, the only feasible split can be 1–0, 0–1 or ½–½. The [worked example](certificates/example1/example1_certificate.json) gives the three plans.

We count one message sent before the first dispatch. The initial request and every EV's energy demand must be met exactly. All EVs are present at the start of the theoretical model and can vary their power continuously until departure.

Two worst-case rates describe exact tracking. The first tends to 1.585 bits per vehicle as fleet size grows with no cap on the horizon. The second tends to one bit per future slot as the horizon grows with no cap on fleet size. With a positive tolerance relative to the capacity still online, the message length stays bounded as both grow.

## The same 40 fleets at two tolerances

Each synthetic fleet has 100 EVs, one initial request and up to 24 future slots. Exact tracking requires **at least six bits on each fleet**. At 2% tolerance, **one bit suffices on 39 fleets**. On A106, exact tracking requires at least 14 bits and the minimum at 2% is two bits. The [paired results](replication/certification/exact_tracking.csv) distinguish lower bounds from certified minima.

## Three questions at 2% tolerance

| Question | Result | Evidence |
| --- | --- | --- |
| What is the minimum to serve **every feasible plan**, allowing the entries to change? | 6 fleets need zero bits, 33 need one, 1 needs two | [Per-fleet minima](replication/certification/continuum/cover.csv) |
| How often do the menus fitted on 50 plans serve a new plan on the same fleet? | 17,936 of 18,000 plans. A single member chosen in hindsight serves 14,449. | [Selection counts](replication/certification/selection.csv) |
| Does passing all 450 held-out tests imply universal coverage? | 33 fitted menus passed every test. Only 27 of those covered every feasible plan. | [Exact checks](replication/certification/independent_pairs/results.json) |

The [replication guide](replication/README.md) explains how to read the arrays, reconstruct the witnesses, and repeat the workplace replays.

## Verify the experiments

The [workday checks](replication/README.md#first-switch-late-charging-and-choice-of-reference) on this branch also cover the reference-plan comparison and the two final slots in Section VII-D. They use the controllers and Table II records in the fixed tsg-v1.1 release. The original tag is unchanged.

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
| Section VII-C | State-based menus at each bit budget | [Fitted policies and benchmarks](replication/experiments/menus) · [Coverage](replication/experiments/menus/results/budget.csv) |
| Table II and Fig. 3 | Nominal demand, increased demand and derated ports on 20 paired dates | [Table](replication/experiments/replay/table.csv) · [Aggregate dispatch](replication/experiments/replay/slots.csv) · [Replay](replication/experiments/replay/replay.py) |
| Section VII-D | First switch, last two active slots and reference selection | [Reproduction guide](replication/README.md#first-switch-late-charging-and-choice-of-reference) · [Daily errors](replication/experiments/replay/reference_days.csv) · [Means and counts](replication/experiments/replay/reference_choice.json) |

## Data and attribution

The synthetic experiment is self-contained. The workday audit starts from aggregate half-hour results. To reconstruct the dispatch decisions from the underlying sessions, follow the [data guide](data_provenance/DATA_PROVENANCE.md) and [replay instructions](replication/README.md#workday-replay). Session records and credentials stay with the data user.

The [BibTeX entry](CITATION.bib) identifies the manuscript. The [MIT license](LICENSE) covers the authors’ code and documentation. ACN-Data and the OPSD and ENTSO-E series retain their own terms.

## Earlier benchmarks

The [earlier index](ARCHIVE.md) maps the initial technical report to its own results and terminology. The [archived technical report](docs/EXTENDED_TECHNICAL_REPORT.pdf) introduced the exact tracking problem and a first upper bound at positive tolerance. The present study also determines the cost per future slot, proves matching bounds in terms of the tolerance and compares exact tracking with a 2% tolerance on the same 40 fleets. Use `python -B verify_all.py` only for the earlier benchmark suite.
