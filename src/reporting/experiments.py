"""Generate the extended numerical report from the checked machine records."""
from reporting.tables import RESULTS, exact, group, measured, num, read_json

SINGLE = ("Fleet or regime=cohort|Target=target_family|n=n|Method / bits=method bits|Anchor=anchor|Fleets / profiles=fleet_clusters scenarios|"
          "Score mean / P95 / max=%mean_error %p95_error %max_error|Within 1% / 2%=%within_1pct %within_2pct|Intervention=%intervention_rate|Build ms / mean rows=mean_build_ms mean_menu_size")
ROLL = "Fleet or regime=cohort|Target=target_family|Method / bits=method bits|Anchor=anchor|"
PEAKS = ("Cases / profiles=cases scenarios|Online peak mean / P95 / max=%peak_online_mean %peak_online_p95 %peak_online_max|"
         "Site peak mean / P95 / max=%peak_sub_mean %peak_sub_p95 %peak_sub_max|Peak kW mean / P95 / max=peak_kw_mean peak_kw_p95 peak_kw_max|Opening-capacity peak mean=%peak_opening_C0_mean")
OTHER = ("Online / site RMSE=%rmse_online_mean %rmse_sub_mean|Within 2% online / 2% site / 5% site=%within_online_2pct %within_sub_2pct %within_sub_5pct|"
         "Intervention=%intervention_rate|Mean slot ms=mean_slot_ms|Active calls / full deliveries=active_slot_calls full_delivery|Max delivery residual=delivery_residual_max|Mean site kW=mean_sub_capacity_kw")
PAIR = ("Budget A4C / comparator=a4c_bits comparator_bits|Comparator=comparator|Clusters / observations=clusters observations|Resamples=bootstrap_replicates|"
        "W / T / L=win tie loss|Gain (pp)=mean_gain_pp|95% CI low / high (pp)=ci95_low_pp ci95_high_pp")
SCALE = ("Depots=fleets|Lower / upper mean menu=menu_lower_mean menu_upper_mean|Upper menu median / P95 / max=menu_upper_median menu_upper_p95 menu_upper_max|"
         "Lower / upper mean bits=bits_lower_mean bits_upper_mean|Upper bits median / P95 / max=bits_upper_median bits_upper_p95 bits_upper_max|Utilization=%mean_utilization")


def rolling(rows):
    return measured(rows,ROLL+PEAKS)+"\n\n"+measured(rows,ROLL+OTHER)


def triple(prefix):
    return " ".join(prefix+"_"+s for s in ("mean","p95","max"))


def render():
    s2=read_json(RESULTS/"SUMMARY_ALL.json")
    s3=read_json(RESULTS/"summary_round3.json")["modules"]
    m=s2["modules"]
    scale,bench,real,eng=[m[k] for k in ("exp4_scaling","exp5b_anchored_controller","exp6b_congested_real_trace","exp7_engineering_scale")]
    core,static=s3["8A"]["core"],s3["8A"]["static"]
    samp,day,lat=s3["8C"],s3["8D"]["daily"],s3["8D"]["latency"]
    intervals=read_json(RESULTS/"benchmark_d_intervals.json")
    fixed3 = {r["method"]:r for r in core["rolling"] if r["cohort"] == "A-smooth" and r["bits"] == 3}
    worst = next(r for r in day["extreme_days"] if r["regime"]=="Stress-2.5x" and r["rank_scope"]=="A4C-3" and r["rank"]==1)
    dynamic_pairs = [r for r in day["paired_contrasts"] if r["a4c_bits"]==3 and r["comparator"]=="LLF-Energy" and r["metric"]=="peak_sub_mean"]
    d_compare = [r for r in core["single_pairs"] if r["cohort"].startswith("D-") and r["comparator"]=="Priority-Portfolio-Menu" and r["a4c_bits"]==3]
    legacy = m["exp5_controller"]
    out=["# Extended experiments",
         "The tables use the same fleets, profiles and workdays as the paper. For a paired comparison, the gain is the comparator’s "
         "tracking error minus A4C’s tracking error, in percentage points (pp). A positive gain favors A4C. Fractions and counts are exact. "
         "The JSON records give the unrounded measurements. [Fleet and replay results](../results/SUMMARY_ALL.json) · "
         "[Equal-budget comparisons, sampling and latency](../results/summary_round3.json) · [Source checksums](../results/source_checks.json)",
         *exact(s2,s3),
         "## Sampled boundary profiles and fleet scaling",
         f"The nested prefixes use {samp['fleets']} fixed depots and {samp['distinct_boundary_profiles']:,} distinct profiles. "
         f"The audit checks {samp['physical_primal_assignments']:,} assignment plans. Bits are calculated per fleet before averaging. "
         "These upper menus cover the sampled family. [Sampling protocol](../src/fleet_and_dispatch/round3/run_sampling.py)",
         measured(samp["table"],"n=n|Band=%epsilon|Profiles per fleet=profiles|Depots=fleets|Mean menu=mean_menu_size|Mean / P95 / max bits=mean_bits p95_bits max_bits|Primal checks / max residual=transport_checks max_highs_residual"),
         group("All Benchmark A/B fleet-size cells",measured(scale["scaling"],"Family=benchmark|n=n|Band=%epsilon|"+SCALE)),
         group("Rate heterogeneity and urgency",measured(scale["heterogeneity"],"Rate ratio=power_ratio|"+SCALE)+"\n\n"+measured(scale["urgency"],"Urgency=urgency|"+SCALE)),
         "## Benchmark D and equal-budget dispatch",
         "D-H emphasizes short idle slack, D-L short active duration and D-LH contains both. Each interval resamples entire depots at equal weight. "
         "Win/tie/loss counts use individual profiles. The pure ordering ablation holds the bit budget fixed. "
         "[Fleet design](../src/fleet_and_dispatch/exp5b_anchored_controller/bench_d.py) · [Cluster bootstrap check](../src/check_statistics.py)",
         measured([dict(family=k,**v) for k,v in bench["benchmark_d_group_means"].items()],
                  "Family=family|Mean H / L challenges=challenge_h challenge_l|Mean K=public_K|Mean utilization=%mean_utilization"),
         "For the energy anchor, the three-bit A4C versus Portfolio difference changes sign across the D strata. "
         "The table gives the cluster interval as well as the individual profile outcomes.",
         measured(d_compare,"Fleet=cohort|n=n|Comparator=comparator|W / T / L=win tie loss|Gain (pp)=mean_gain_pp|95% CI low / high (pp)=ci95_low_pp ci95_high_pp"),
         group("Full ordering ablation by size, method and bit budget",measured(bench["d_ordering"],
               "Fleet / n=benchmark n|Method / bits=method bits|Depots / profiles=cases scenarios|Score mean / P95 / max=%mean_error %p95_error %max_error|Within 1% / 2%=%within_1pct %within_2pct|Intervention=%intervention_rate|Build ms / mean rows / full-budget depots=mean_build_ms mean_menu_size cases_with_full_budget")),
         group("Every ordering contrast with its fleet-cluster interval",measured(intervals,
               "Fleet / n=benchmark n|Method / ablation=menu ablation|Bits=bits|Depots / profiles=fleets scenarios|Resamples=bootstrap_replicates|W / T / L=wins ties losses|Mean / P95 gain (pp)=+mean_advantage +p95_advantage|95% CI low / high (pp)=+mean_difference_ci95_lo +mean_difference_ci95_hi")),
         group("Equal-budget single-step results for A, B and D with both anchor sensitivities",measured(core["single"],SINGLE)),
         group("All equal-budget fleet-cluster contrasts",measured(core["single_pairs"],"Fleet / n=cohort n|Anchor=anchor|"+PAIR)),
         group("Synthetic rolling dispatch and physical delivery",rolling([r for r in core["rolling"] if r["n"] is not None])),
         f"On smooth Benchmark A at the three-bit budget, {100*fixed3['Priority-Portfolio-Menu']['within_sub_2pct']:.2f}% of Portfolio "
         f"trajectories and {100*fixed3['A4C-Menu']['within_sub_2pct']:.2f}% of A4C trajectories meet the fixed-site 2% peak band. "
         "Single-state anchor dominance does not imply dominance over another menu's trajectory.",
         group("Original unanchored A/B single-step control benchmarks",measured(legacy["single_step"],
               "Fleet / n=benchmark n|Method / bits=method bits|Fleets / targets=fleets scenarios|Mean / P95 / max score=%mean_error %p95_error %max_error|Within 1% / 2%=%within_1pct %within_2pct|Mean build ms=mean_menu_build_ms|Mean / minimum menu rows=mean_effective_menu_size min_effective_menu_size|Full-budget depots=full_budget_fleets")),
         group("Original unanchored rolling control benchmarks",measured(legacy["rolling"],
               "Fleet / n=benchmark n|Method / bits=method bits_per_slot|Fleets / paths=fleets trajectories|Mean / P95 / max score=%mean_error %p95_error %max_error|Within 1% / 2%=%within_1pct %within_2pct|Mean RMSE=%mean_trajectory_rmse|Slot ms / mean menu=mean_step_ms mean_effective_menu_size|Deliveries / max residual=full_delivery_trajectories max_delivery_residual")),
         group("Original anchored A/B single-step control benchmarks",measured(bench["single_step"],
               "Fleet / n=benchmark n|Method / bits=method bits|Depots / targets=cases scenarios|Mean / P95 / max score=%mean_error %p95_error %max_error|Within 1% / 2%=%within_1pct %within_2pct|Intervention=%intervention_rate|Build ms / mean rows / full-budget depots=mean_build_ms mean_menu_size cases_with_full_budget")),
         "## JPL sessions and independent OPSD targets",
         "Nominal uses observed remaining demand. Stress-2.5x scales demand and clips it to 95% of individually available energy. Stress-Derate50 halves "
         "the available rate and applies the same cap to observed demand. The denominators are session appearances across snapshots or workdays. "
         "[Data provenance](../data_provenance/DATA_PROVENANCE.md)",
         measured(real["utilization"],"Replay=kind|Regime=regime|States=states|Clipped / total=clipped_sessions sessions|Clipped kWh=clipped_energy_kwh|Mean / capacity-weighted utilization=%mean_utilization %utilization_weighted_by_capacity|Projected first totals=projected_first_totals"),
         "Online capacity varies by slot. Static site capacity sums the initial port ratings. Dynamic site capacity uses the rated installation under "
         "the corresponding regime. All tracking scores use the original reference. Measured replay energy is in kWh.",
         group("Static finite menus for every target family in the archive",measured(real["menu"],
               "Regime=regime|Family=target_family|Band=%epsilon|Snapshots=snapshots|Lower / upper mean menu=mean_menu_lower mean_menu_upper|P95 upper=p95_menu_upper|Mean bits=mean_advice_bits|One-row snapshots / assigned profiles=one_action_snapshots verified_assigned_profiles")),
         group("Static first-action scores for LLF, A4C, Portfolio, Convex and controls",measured(static["single"],SINGLE)),
         group("Static rolling replay by method, budget and target family",rolling(static["rolling"])),
         group("Dynamic rolling replay by method and budget",rolling([r for r in core["rolling"] if r["n"] is None])),
         group("All paired workday intervals for both peak metrics",measured(day["paired_contrasts"],
               "Regime=regime|Metric=metric|"+PAIR+"|A4C / comparator mean (%)=a4c_mean_percent comparator_mean_percent")),
         "The following within-day comparisons hold the workday and regime fixed. The mean site-peak gain is expressed relative to LLF-E.",
         measured(dynamic_pairs,"Regime=regime|Days=clusters|W / T / L=win tie loss|Gain (pp)=mean_gain_pp|95% CI low / high (pp)=ci95_low_pp ci95_high_pp"),
         "### Workday peaks and departure overlap",
         "Rankings use absolute kW within each regime and scope. A deadline lower bound means the required dispatch exceeds the reference. "
         "Arrival and departure counts refer to the same local half-hour. Daily maximum online percentage can occur in another slot.",
         f"For A4C at three bits under demand stress, the largest kW peak was at {worst['time_local']} on {worst['date']}. "
         f"The target was {worst['p_ref_kw']:.2f} kW and the feasible lower bound was {worst['feasible_lower_kw']:.2f} kW. "
         f"The observed {worst['observed_departures_in_slot']} departures in that half-hour coincided with a deadline-driven "
         f"{worst['peak_kw']:.2f} kW deviation.",
         measured(day["extreme_days"],"Regime=regime|Scope / rank=rank_scope rank|Day / local time=date time_local|Method / bits=method bits|Peak kW=peak_kw|Site / online % at kW peak=peak_pct_installation at_kw_peak_pct_online|Day max online %=trajectory_max_pct_online|Ref / actual kW=p_ref_kw implemented_kw|Lower / upper kW=feasible_lower_kw feasible_upper_kw|Arrivals / departures=observed_arrivals_in_slot observed_departures_in_slot|Binding condition=reason_label"),
         "## Joint encoder latency and communication",
         f"Measurements use {lat['hardware']['cpu_model_exact'][0]}. The timed phase has one worker. Each joint time uses contiguous clock readings, "
         "and its P95 and maximum use the distribution of per-call totals. Sparse HiGHS reference solves follow the timed calls. "
         "[Per-call clock readings and scores](../results/joint_latency_trials.json)",
         measured(lat["table"],"EVs / bits=n bits|Fleets / targets per fleet=fleets targets_per_fleet|Calls / HiGHS scores=complete_calls direct_highs_lp_checks|"
                  +"Build ms (mean / P95 / max)="+triple("build_ms")+"|Encode ms (mean / P95 / max)="+triple("encode_ms")+
                  "|Joint ms (mean / P95 / max)="+triple("total_build_plus_encode_ms")+"|Max HiGHS gap=max_sparse_highs_gap")]
    row=next(r for r in eng["latency"] if r["n"]==max(eng["sizes"]) and r["bits"]==3)
    stages=[("Build ms","public_build_ms"),("Rank ms","rank_ms"),("Minimax ms","minimax_ms"),("Tie ms","tie_selection_ms"),
            ("Encoder ms","projected_encoder_ms"),("Primal encoder ms","sparse_highs_encoder_ms"),("Lookup µs","~decoder_lookup_ms")]
    out += [f"The {row['n']:,}-EV, {row['bits']}-bit in-memory row-view lookup averaged {1000*row['decoder_lookup_ms_mean']:.3f} µs. "
            f"This measures indexing a decoded action in memory. Across {lat['calls']} joint calls the maximum absolute objective gap was {lat['max_dinkelbach_highs_gap']:.2e}.",
            group("All stage timings by fleet size and budget (mean / P95 / maximum)",measured(eng["latency"],
                  "n / bits=n bits|Timed / primal samples=samples sparse_highs_samples|"+"|".join(label+"="+triple(k) for label,k in stages)+"|Max primal gap=max_sparse_highs_score_gap")),
            "Downlink counts additional coordination bits per slot under shared public state. Byte alignment rounds each payload up to an integral byte. "
            "The optional public-state telemetry example is shown separately. Dashes mark inapplicable or unmeasured quantities.",
            measured(eng["translation"],"n=n|Architecture=architecture|Mean C0 MW=C0_mean_MW|2% C0 kW=target_band_2pct_C0_kw|Downlink bits=downlink_coordination_bits_per_slot|Equivalent / aligned bytes=downlink_payload_byte_equivalent downlink_byte_aligned_payload|Additional uplink / example state bits=uplink_additional_coordination_bits_per_slot uplink_public_state_example_bits_per_slot|Offline matrix / curve bytes=per_car_offline_matrix_bytes aggregate_offline_curve_bytes"),
            measured(eng["translation"],"n=n|Architecture=architecture|Finite bit lower / upper=exact_advice_certified_bits_lower exact_advice_certified_bits_upper|Leading bits / aligned bytes=exact_advice_leading_term_bits exact_advice_leading_term_ceil_byte_aligned|log10 actions / lower table bytes=log10_3_to_n_actions log10_lower_menu_table_bytes|Mean / P95 / max kW=peak_kw_mean peak_kw_p95 peak_kw_max|P95 MW=peak_MW_p95|Within 2% online / site=%within_2pct_online_measured %within_2pct_sub_measured|Scope=tracking_scope")]
    return "\n\n".join(out)+"\n"
