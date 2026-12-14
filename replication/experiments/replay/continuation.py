"""Measure when a recorded allocation first makes a tracking band unattainable.

Run on the processed session days as in replication/README.md. All LPs use
the same per-vehicle constraints as the replay. Times are zero-based half-hours
since 07:00. No session records appear in the day-level output.
"""

import argparse
import csv
from pathlib import Path

import replay  # isort: skip  # Set thread limits before importing NumPy.
import numpy as np
import reference_choice as rc
from common.transport import solve
from fleet_and_dispatch.exp5b_anchored_controller.anchored import select_anchored_code
from fleet_and_dispatch.round3.menus import A4C, ENERGY, PORTFOLIO, build, dispatch
from scipy import sparse
from workday_checks import check

HERE = Path(__file__).resolve().parent
DT = replay.DT
BAND = 0.02
TOL = 1e-8
LP = replay.WindowLP
MODES = ("published", "peak", "ramp")


def load(path):
    with path.open(encoding="utf8", newline="") as data:
        return list(csv.DictReader(data))


def case(source, i, regime):
    with np.load(source / f"dynamic{i:02d}.npz", allow_pickle=False) as raw:
        init = raw["capacity_kwh"]
        d, stress = replay.transformed(raw["demand_kwh"], init.sum(axis=1), regime)
        f = stress["power_derating"]
        return init * f, d, raw["measured_grid_shape"], f


def second_objective(cap, d, shape, choice, p0=None):
    def with_opening(c, *, bounds, A_eq, b_eq, A_ub, b_ub):
        lp = LP(cap)
        row = sparse.hstack([lp.cols[0], sparse.csr_matrix((1, len(c) - lp.size))])
        return solve(
            c,
            bounds=bounds,
            A_eq=sparse.vstack([A_eq, row], format="csr"),
            b_eq=np.r_[b_eq, p0],
            A_ub=A_ub,
            b_ub=b_ub,
        )

    details = []
    cls = rc.new_model(LP, choice, solve if p0 is None else with_opening, details, DT)
    p, witness, signal, opt, _ = cls(cap).project(d, shape)
    check(abs(abs(p - signal).sum() - opt) < TOL, "external deviation")
    check(np.max(abs(witness.sum(axis=0) - p)) < TOL, "plan feasibility")
    check(p0 is None or abs(p[0] - p0) < TOL, "opening power")
    return p, details[0]


def plan_set(cap, d, shape):
    p, _, signal, opt, _ = LP(cap).project(d, shape)
    for tag in MODES:
        if tag == "published":
            q, fixed, details = p, p, {}
        else:
            q, details = second_objective(cap, d, shape, tag)
            fixed, _ = second_objective(cap, d, shape, tag, p[0])
        check(max(abs(abs(x - signal).sum() - opt) for x in (fixed, q)) < TOL, "same L1")
        yield tag, q, fixed, details


def opening_check(cap, d, p, first):
    """Require exact continuation from LLF's original first column."""
    lp = LP(cap[:, 1:])
    eq = sparse.vstack([lp.rows, lp.cols], format="csr")
    res = solve(
        np.zeros(lp.size), bounds=lp.bounds, A_eq=eq, b_eq=np.r_[np.maximum(0, d - first), p[1:]]
    )
    check(res.success, "no exact continuation from 07:00 LLF allocation")
    x = np.zeros_like(cap)
    x[:, 0] = first
    x[lp.row, 1 + lp.col] = res.x
    err = max(
        abs(x.sum(axis=1) - d).max(), abs(x.sum(axis=0) - p).max(), np.max(-x), np.max(x - cap)
    )
    check(err < TOL, "opening feasibility")
    return err


def rollout(cap, d, p, rating, methods):
    out, _ = replay.dynamic(cap, d, p, rating, methods, 52 * rating[0] / DT, slot_hours=DT)
    plans = out["plans"][:, 0]
    check(
        np.max(abs(plans.sum(axis=1) - d)) < TOL
        and max(np.max(-plans), np.max(plans - cap.T)) < TOL,
        "physical schedule",
    )
    return plans


def best(cap, d, p, weights, total=None):
    """Minimize future peak relative error, optionally fixing current sum."""
    if not cap.size or np.max(cap) == 0:
        check(np.max(abs(d)) < TOL and np.max(abs(p), initial=0) < TOL, "empty window with loads")
        return 0.0
    lp = LP(cap)
    eq, rhs = lp.peak_eq, d
    if total is not None:
        eq = sparse.vstack(
            [eq, sparse.hstack([lp.cols[0], sparse.csr_matrix((1, 1))])], format="csr"
        )
        rhs = np.r_[rhs, total]
    ub = sparse.hstack(
        [sparse.vstack([lp.cols, -lp.cols]), -np.tile(weights, 2)[:, None]], format="csr"
    )
    sol = solve(lp.peak_c, A_eq=eq, b_eq=rhs, A_ub=ub, b_ub=np.r_[p, -p], bounds=lp.peak_bounds)
    check(sol.success, str(sol.message))
    x = sol.x[:-1]
    check(
        max(
            np.max(abs(eq @ sol.x - rhs)),
            np.max(x - lp.maxima),
            np.max(-x),
            np.max(abs(lp.cols @ x - p) - sol.fun * weights),
        )
        < TOL,
        "continuation residual",
    )
    return sol.fun


def menu_choices(cap, rest, total, ratings, p):
    """Run both three-bit rules at a common state with their usual online score."""
    live = cap[:, 0] > 0
    last = cap.shape[1] - 1 - (cap > 0)[:, ::-1].argmax(axis=1)
    hi = np.minimum(rest, cap[:, 0])
    lo = np.minimum(hi, np.maximum(0, rest - cap[:, 1:].sum(axis=1)))
    c, e, d = ratings[live], last[live], rest[live]
    b = (lo[live], hi[live])

    def full(v):
        a = np.zeros_like(rest)
        a[live] = v
        check(
            abs(a.sum() - total) < TOL and max(np.max(lo - a), np.max(a - hi)) < TOL,
            "menu candidate",
        )
        return a

    ans = {
        "llf": full(dispatch(ENERGY, c, e, d, total, b)),
        "prop": full(dispatch("Uniform-Fraction", c, e, d, total, b)),
    }
    for label, rule in [("a4c", A4C), ("portfolio", PORTFOLIO)]:
        cand = build(rule, c, e, d, total, 3, ENERGY, None, b)
        scores = [
            best(cap[:, 1:], np.maximum(0, rest - full(v)), p[1:], cap[:, 1:].sum(axis=0))
            for v in cand
        ]
        j, _ = select_anchored_code(cand, scores, cand[0])
        ans[label] = full(cand[j])
    return ans


def peaks(plan, p, w):
    error = abs(plan.sum(axis=1) - p)
    check(np.max(error[w == 0], initial=0) < TOL, "offline draw")
    return np.divide(error, w, out=np.zeros_like(p), where=w > 0)


def diagnose(cap, d, p, ratings, x, w):
    """Trace the LLF prefix up to the first loss. Return zero-based indices."""
    rel = peaks(x, p, w)
    bad = np.flatnonzero(rel > BAND + TOL)
    if not len(bad):
        return None
    first = int(bad[0])
    before = 0.0
    rest = d.copy()
    for t in range(first + 1):
        rem = np.maximum(0, rest - x[t])
        ub = float(np.max(rel[: t + 1]))
        after = max(ub, best(cap[:, t + 1 :], rem, p[t + 1 :], w[t + 1 :]))
        check(before <= after + TOL and after <= max(rel) + TOL, "nested feasible sets")
        if after > BAND + TOL:
            total = float(x[t].sum())
            fixed = max(ub, best(cap[:, t:], rest, p[t:], w[t:], total))
            check(before <= fixed + TOL and fixed <= after + TOL, "aggregate bound")
            alt = menu_choices(cap[:, t:], rest, total, ratings, p[t:])
            check(np.max(abs(x[t] - alt.pop("llf"))) < TOL, "common state")
            at = {
                k: max(ub, best(cap[:, t + 1 :], np.maximum(0, rest - v), p[t + 1 :], w[t + 1 :]))
                for k, v in alt.items()
            }
            check(min(at.values()) >= fixed - TOL, "menu versus optimum")
            return dict(
                loss=t,
                miss=first,
                error_kw=abs(total - p[t]) / DT,
                peak_so_far_pct=100 * ub,
                before_pct=100 * before,
                after_pct=100 * after,
                fixed_sum_pct=100 * fixed,
                **{k + "_pct": 100 * v for k, v in at.items()},
            )
        rest = rem
        before = after
    raise ArithmeticError("failure without a loss")


def run(source, root=HERE):
    saved = load(root / "slots.csv")
    refs = {
        (r["reference"], r["regime"], int(r["day"])): r for r in load(root / "reference_days.csv")
    }
    days, events = [], []
    for regime in replay.REGIMES:
        records = [r for r in saved if r["regime"] == regime]
        for i in range(20):
            cap, d, shape, scale = case(source, i, regime)
            ratings = np.full(len(d), replay.CAP_KW * DT * scale)
            norms = {"online": cap.sum(axis=0), "site": np.full(len(shape), 52 * ratings[0])}
            for tag, p, locked, details in plan_set(cap, d, shape):
                key = {"regime": regime, "day": i + 1, "reference": tag}
                ref = refs[tag, regime, i + 1]
                check(
                    all(abs(v - float(ref[k])) < TOL for k, v in details.items()), "tie selection"
                )
                x = rollout(cap, d, p, ratings, replay.METHODS[:1])[0]
                if tag == "published":
                    first = x[0]
                    archived = records[i * 28 : (i + 1) * 28]
                    for target, plan in [("target_kw", p), ("llf_kw", x.sum(axis=1))]:
                        check(
                            max(abs(plan / DT - [float(r[target]) for r in archived])) < TOL,
                            "original replay",
                        )
                y = (
                    x
                    if tag == "published"
                    else rollout(cap, d, locked, ratings, replay.METHODS[:1])[0]
                )
                check(max(abs(y[0] - first)) < TOL, "shared first allocation")
                res = opening_check(cap, d, locked, first)
                item = dict(key, open_residual_kwh=res)
                for norm, w in norms.items():
                    llf = max(peaks(x, p, w)) * 100
                    check(abs(llf - float(ref["llf_" + norm + "_pct"])) < TOL, "archived day")
                    item["fixed_" + norm + "_pct"] = max(peaks(y, locked, w)) * 100
                    result = diagnose(cap, d, p, ratings, x, w)
                    if result is not None:
                        events.append(dict(key, norm=norm, **result))
                days.append(item)
    return days, events


def output(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new output directory")
    args = ap.parse_args()
    results = run(args.source)
    args.out.mkdir(parents=True)
    for file, rows in zip(("opening.csv", "losses.csv"), results):
        output(args.out / file, rows)
        print(file, len(rows))
