"""Recompute an exact two-choice dispatch example from measured workday 14.

The aggregate plans are constructed, not historical site requests. All
schedules below have identical aggregate demand through the 18:00 slot.
The primary cost is the L1 distance to the scaled external signal. The
alternative plan need not minimize the secondary ramp objective.
"""

import argparse
import json
from pathlib import Path

from continuation import (
    DT,
    LP,
    case,
    check,
    load,
    np,
    peaks,
    plan_set,
    replay,
    rollout,
    solve,
    sparse,
)

HERE = Path(__file__).resolve().parent
A, B, H = 22, 23, 24  # 18:00, 18:30 and start of 19:00–21:00
BAND = 0.02
TOL = 1.0e-8


def near(x, y):
    check(np.max(np.abs(np.asarray(x) - y)) <= TOL, "different values")


def two_schedules(lp, demand, first, second, through, exact_prefix):
    """Minimize online tolerance with identical allocations up to a given slot.

    If exact_prefix is False, even the common history may depart from the
    aggregate requests. Slot zero remains exact. Each EV must still finish.
    """
    n = lp.size
    k = through + 1 if exact_prefix else 1
    eq = sparse.vstack([lp.rows, lp.cols[:k]], format="csr")
    fix = sparse.eye(n, format="csr")[lp.col <= through]
    rows = sparse.vstack([sparse.block_diag([eq, eq]), sparse.hstack([fix, -fix])])
    beq = np.r_[demand, first[:k], demand, second[:k], np.zeros(fix.shape[0])]
    totals = sparse.block_diag([lp.cols, lp.cols])
    q = np.r_[first, second]
    ub = sparse.hstack([sparse.vstack([totals, -totals]), -np.tile(lp.online, 4)[:, None]])
    res = solve(
        np.r_[np.zeros(2 * n), 1.0],
        A_eq=sparse.hstack([rows, sparse.csr_matrix((rows.shape[0], 1))], format="csr"),
        b_eq=beq,
        A_ub=ub.tocsr(),
        b_ub=np.r_[q, -q],
        bounds=np.vstack([lp.bounds, lp.bounds, [[0.0, None]]]),
    )
    check(res.success, "common dispatch optimization")
    near(rows @ res.x[:-1], beq)
    check(np.max(ub @ res.x - np.r_[q, -q]) < TOL, "common tolerance residual")
    return res.fun


def audit(path=HERE / "evening.json"):
    """Check sufficiency, necessity and the two denominators from aggregates."""
    x = json.loads(path.read_text("utf8"))
    p, alt = [np.array(x[k]) for k in ("ramp_kwh", "alternative_kwh")]
    online = np.array(x["online_kwh"])
    signal = np.array(x["signal_kwh"])
    near(p[0], alt[0])
    near(p.sum(), alt.sum())
    check(np.all((p >= 0) & (p <= online + TOL)), "Ramp slot limits")
    check(np.all((alt >= 0) & (alt <= online + TOL)), "alternative slot limits")
    check(np.all(signal[1:] > online[1:]), "all feasible tails below signal")
    near(abs(p - signal).sum(), abs(alt - signal).sum())
    lo, hi = p[2:].sum(), alt[2:].sum()
    near(lo, p.sum() - x["rank_1800_1830_kwh"])
    near(hi, x["rank_1800_tail_kwh"] - p[0])
    small, large = x["remaining_kwh"]
    c = x["limit_1830_kwh"]
    near(small - c, lo)
    near(large, hi)
    check(small < large and large - c <= small, "overlapping coverage intervals")
    margin = hi - lo - c
    check(online[1] > online[2:].sum(), "tail capacity")
    check(margin > 2 * BAND * online[2:].sum(), "online obstruction")
    near(x["joint_minimum_pct"], 100 * margin / (2 * online[2:].sum()))
    near(margin, large - small)
    check(0 < margin < BAND * x["site_kwh"], "one site allocation")
    near(p[1] - x["llf_1830_kwh"], margin)
    near(x["joint_before_pct"], 0.0)
    check(x["max_residual_kwh"] < TOL, "calculation residual")
    return x


def run(source, root=HERE):
    i = 13
    dates = sorted({v["date"] for v in load(root / "slots.csv")})
    check(dates[i] == "2019-09-30", "day order")
    cap, d, shape, factor = case(source, i, replay.REGIMES[0])
    lp = LP(cap)
    _, _, signal, opt, _ = lp.project(d, shape)
    p = next(tg for tag, tg, _, _ in plan_set(cap, d, shape) if tag == "ramp")
    c = replay.CAP_KW * DT * factor
    rates = np.full(len(d), c)
    live = np.flatnonzero(cap[:, H:].sum(axis=1) > 0)
    check(len(live) == 1, "last vehicle")
    j = live[0]
    check(np.all((cap[:, A] > 0) | (cap[:, B:].sum(axis=1) == 0)), "no further arrivals")
    near(cap[j, B], c)
    check(np.all(lp.online[B:] < signal[B:]), "primary objective")
    y = rollout(cap, d, p, rates, replay.METHODS)
    llf, _, port = y
    for plan in y:
        near(plan[:A], llf[:A])
        near(plan[:B].sum(axis=1), p[:B])
    near(port.sum(axis=1), p)
    small, large = d[j] - port[:B, j].sum(), d[j] - llf[:B, j].sum()
    # Bounds over ALL feasible schedules at the aggregate prefix, with no
    # restriction to any previously chosen EV allocation.
    d1 = np.minimum(d, cap[:, A : B + 1].sum(axis=1)).sum()
    d2 = np.minimum(d, cap[:, A] + cap[:, H:].sum(axis=1)).sum()
    lo = p[A:].sum() - d1
    hi = d2 - p[A]
    near([small - c, large], [lo, hi])
    near(p[H:].sum(), lo)
    # Independently optimize allowed suffix energy with the full prefix fixed.
    eq = sparse.vstack([lp.rows, lp.cols[:B]], format="csr")
    rhs = np.r_[d, p[:B]]
    residuals = []
    optima = []
    for sign in (1, -1):
        z = solve(sign * (lp.col >= H).astype(float), bounds=lp.bounds, A_eq=eq, b_eq=rhs)
        check(z.success, "prefix feasibility")
        residuals.extend([abs(eq @ z.x - rhs).max(), np.max(-z.x), np.max(z.x - lp.maxima)])
        optima.append(sign * z.fun)
    near(optima, [lo, hi])
    # Choose a specific high-energy tail by filling the last slot first.
    alt = p.copy()
    alt[B] = p[B:].sum() - hi
    alt[H:] = 0
    left = hi
    for t in reversed(range(H, len(p))):
        alt[t] = min(left, cap[j, t])
        left -= alt[t]
    near(left, 0.0)
    near(abs(alt - signal).sum(), opt)
    y_alt = rollout(cap, d, alt, rates, replay.METHODS)
    near(y_alt[0][:B], llf[:B])
    near(y_alt[0].sum(axis=1), alt)
    residuals.extend([abs(abs(v - signal).sum() - opt) for v in (alt, p)])
    # With the earlier prefix fixed, each of the two actions handles the
    # whole closed interval [remaining-c, remaining] in the proof. Exercise
    # the implementation on both splits of the last two active slots.
    targets = np.unique(np.r_[np.linspace(lo, hi, 101), small, large - c])
    for energy in targets:
        for reverse in (False, True):
            q = alt.copy()
            q[B] = p[B:].sum() - energy
            q[H:] = 0.0
            left = energy
            order = range(H, len(p))
            for t in reversed(order) if reverse else order:
                q[t] = min(left, cap[j, t])
                left -= q[t]
            near(left, 0.0)
            chosen = port if energy <= small else llf
            x = chosen.copy()
            x[B] = np.maximum(0.0, d - chosen[:B].sum(axis=0))
            x[B, j] -= energy
            x[H:] = 0.0
            x[H:, j] = q[H:]
            residuals.extend(
                [
                    abs(x.sum(axis=0) - d).max(),
                    abs(x.sum(axis=1) - q).max(),
                    np.max(-x),
                    np.max(x - cap.T),
                    abs(abs(q - signal).sum() - opt),
                ]
            )
            z = rollout(cap, d, q, rates, replay.METHODS[:1])[0]
            check(max(abs(z.sum(axis=1) - q)) <= large - small + TOL, "LLF site bound")
            check(max(peaks(z, q, np.full(len(p), 52 * c))) <= BAND, "site band")
    joint = two_schedules(lp, d, p, alt, A, False)
    near(joint, two_schedules(lp, d, p, alt, A, True))
    before = two_schedules(lp, d, p, alt, A - 1, True)
    near(before, 0.0)
    check(max(residuals) < TOL, "tail schedule")
    return {
        "day": i + 1,
        "scenario": "Nominal",
        "reference": "ramp",
        "start_slot": A,
        "ramp_kwh": p[A:].tolist(),
        "alternative_kwh": alt[A:].tolist(),
        "online_kwh": lp.online[A:].tolist(),
        "signal_kwh": signal[A:].tolist(),
        "rank_1800_1830_kwh": d1,
        "rank_1800_tail_kwh": d2,
        "remaining_kwh": [small, large],
        "limit_1830_kwh": c,
        "site_kwh": 52 * c,
        "llf_1830_kwh": llf[B].sum(),
        "joint_minimum_pct": 100 * joint,
        "joint_before_pct": 100 * before,
        "max_residual_kwh": max(residuals),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.source:
        summary = run(args.source)
        if args.out:
            with args.out.open("x", encoding="utf8", newline="\n") as out:
                out.write(json.dumps(summary, indent=2) + "\n")
            audit(args.out)
        else:
            check(summary == audit(), "recomputed evening summary")
    elif args.out:
        ap.error("--out requires --source")
    else:
        audit()
    print(
        "Two exact intervals cover the aggregate prefix family. One index bit is necessary at 2% online. LLF alone meets the site band."
    )
