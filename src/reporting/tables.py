"""Markdown tables with explicit units and joined statistics."""
from common.io import CERTIFICATES, REPO, read_json, records
from fractions import Fraction
from math import comb

RESULTS = REPO / "results"


def num(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.4e}" if 0 < abs(x) < 1e-4 or abs(x) >= 1e6 else f"{x:.4f}"
    return str(x)


def table(head, rows):
    def line(cells):
        return "| " + " | ".join(str(x).replace("|", "&#124;") for x in cells) + " |"
    return "\n".join([line(head), line(["---"]*len(head)), *map(line, rows)])


def group(title, body):
    return f"<details>\n<summary>{title}</summary>\n\n{body}\n\n</details>"


def measured(rows, fields):
    """Each descriptor has a heading and one or more source keys in display order."""
    def val(r, f):
        x = r[f.lstrip("%+~")]
        if x is None:
            return "—"
        if f.startswith("%"):
            return num(100*x) + "%"
        if f.startswith("+"):
            return num(100*x)
        if f.startswith("~"):
            return num(1000*x)
        return num(x)
    specs = [line.split("=", 1) for line in fields.split("|")]
    return table([h for h,_ in specs], ([" / ".join(val(r,f) for f in keys.split()) for _,keys in specs] for r in rows))


def exact(s2, s3):
    m = s2["modules"]
    e5, sweep, code = [m[k] for k in ("exp1_e5","exp2_tol_sweep","exp3_coding_lb")]
    ex = s3["8B"]
    en = read_json(CERTIFICATES / "enumeration/summary.json")
    pop = s2["historical_audit"]["results"]["FLEX_S01"]["receipt"]
    a = s2["exact_audits"]["exp2_tol_sweep"]
    b = s2["exact_audits"]["exp3_coding_lb"]
    ext = read_json(CERTIFICATES / "grid_completion/derived.json")
    maps = {f: {Fraction(r["epsilon_num"],r["epsilon_den"]):r for r in rows} for f,rows in sweep["sweeps"].items()}
    updated = {Fraction(r["exact_fraction"]):r["menu_upper"] for r in s2["e5_refinement"]["results"]}
    pairs = comb(e5["curves"],2)
    grid = []
    for eps in sorted(maps["E3"]):
        row, status = [str(eps), num(100*float(eps))+"%"], "original sweep"
        for fam in ("E3","E4","E5"):
            r = maps[fam].get(eps)
            if r:
                n, yes, no = (r[k] for k in ("menu_upper","compatible_pairs","incompatible_pairs"))
                if fam=="E5" and eps in updated:
                    n, status = updated[eps], "original refinement"
            elif eps==Fraction(ext["epsilon"]):
                n,yes = ext["menu_size"],ext["compatible_pairs"]
                no,status = pairs-yes,"additional certificate"
            else:
                if str(eps) not in ext["nested_tolerances"]:
                    raise ValueError("Missing grid cell")
                ref=maps[fam][Fraction(ext["nested_source_tolerance"])]
                n,yes,no = (ref[k] for k in ("menu_upper","compatible_pairs","incompatible_pairs"))
                status="nesting"
            row.append(f"{n} · {yes}/{no}")
        grid.append([*row,status])
    def vec(v):
        return "(" + ", ".join(str(Fraction(x,ex["scale"])) for x in v) + ")"
    return [
        "## Exact fibers, menus and cuts",
        f"Example 1 has {ex['feasible_controls']} plans, {ex['strict_integer_cuts']} strict coordinate cuts and {ex['zero_tolerance_menu']} "
        f"singleton first actions. The integer enumeration covers {en['counts']['configs']} configurations, {en['counts']['schedules']:,} schedules, "
        f"{en['counts']['states']:,} states and {en['counts']['fibers']:,} fibers, with {en['uncovered']} uncovered. In "
        f"{pop['population_diagnostics']['some_integer_actions_outside_menu']:,} fibers at least one feasible integer action lies outside the menu "
        "and another provides the required intersection.",
        table(["Example","Aggregate profile","Singleton first action","Strict cuts"],([r["example"],vec(r["p_scaled"]),vec(r["first_scaled"]),len(r["cuts"])] for r in ex["instances"])),
        table(["E5 scaled first total","Vertices","Interior crossings","Plans","Strict cuts","Min integer deficit"],
              ([r["p020"],r["vertices"],sum(r["axis_interiors"]),r["feasible_controls"],r["infeasible_directions"],r["min_cut_deficit"]] for r in (e5,e5["nondegenerate_control"]))),
        "Each cell gives the exact finite-family menu size and compatible / incompatible unordered pair counts. At zero tolerance there is also a matching global upper bound. "
        "[Original tolerance sweep](../certificates/exp2_tol_sweep/raw) · [Additional E5 certificates](../certificates/grid_completion)",
        table(["Exact tolerance","Band","E3 menu · yes/no","E4 menu · yes/no","E5 menu · yes/no","E5 evidence"],grid),
        f"The original E5 sweep covers {len(sweep['sweeps']['E5'])} tolerances. For the additional entry at {ext['epsilon']}, a separate certificate reconstructs the pair facets "
        f"from the stored singleton curves. The two rows marked nesting reuse the common action at {ext['nested_source_tolerance']}, which remains feasible at both larger tolerances.",
        measured(sweep["critical"]["step_transitions"],"E3 transition=epsilon|Menu immediately below=menu_before|Menu at threshold=menu_at|Bits at threshold=bits_at"),
        f"The sweep audit verifies {a['e3_exact_subfamily_thresholds']:,} E3 subfamily thresholds, {a['exact_projection_pair_checks']:,} E4/E5 pair projections, "
        f"{a['positive_pair_plans']:,} positive pair plans, {a['hoffman_cuts']:,} strict cuts, {a['grid_menu_plans']:,} grid assignments and "
        f"{a['critical_menu_plans']} critical-point assignments. At 2% the E3 tuple (compatible, incompatible, feasible subfamilies, menu) is {tuple(a['tol01_reproduction'])}.",
        measured([dict(case=k,**v) for k,v in code["cases"].items()],
                 "Case=case|k=k|Band=epsilon|Words=code_size|Min Hamming=min_distance|Analytical pairs=analytical_pairs|Strict cuts=flow_pairs|Min separation margin=min_separation_margin|Min cut gap=min_hoffman_deficit|Lower bits=bits_lower"),
        f"The clone audit checks {b['clone_original_plans']} exact plans, {b['clone_positive_plans']} band-feasible shared-action plans and {b['clone_cuts']} strict cuts. "
        f"The analytic transition is {code['D']['exact_threshold']}. [Clone proof](PROOF_DETAILS.md)",
        table(["Cloned fleet","Clones per parent","Exact band","Common action feasible"],([r["n"],r["clones_per_original"],str(Fraction(r["eps_num"],r["eps_den"])),r["compatible"]] for r in records(CERTIFICATES/"exp3_coding_lb/clones.jsonl"))),
    ]
