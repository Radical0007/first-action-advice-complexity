"""Exact arithmetic for Section VII-D and Fig. 3.

Default: check aggregate identities against the released replay, using the
standard library. With --source also reconstruct an exact dispatch vertex
from the processed input. No session records or per-EV schedules are saved.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def solve_rational(n, eqs):
    """Sparse elimination over the rationals. Require a unique solution."""
    pivots = {}
    for v, b in eqs:
        row = {i: F(x) for i, x in v.items() if x}
        while row:
            i = min(row)
            d = row[i]
            if i not in pivots:
                pivots[i] = ({k: x / d for k, x in row.items() if k != i}, b / d)
                break
            del row[i]
            w, u = pivots[i]
            b -= d * u
            for k, x in w.items():
                val = row.get(k, 0) - d * x
                if val:
                    row[k] = val
                elif k in row:
                    del row[k]
        else:
            assert b == 0, ("inconsistency", float(b))
    assert len(pivots) == n, (n, len(pivots))
    v = [F(0)] * n
    for j in reversed(range(n)):
        row, b = pivots[j]
        v[j] = b - sum(v[i] * x for i, x in row.items())
    return v


def reconstruct(src):
    """Rebuild the Ramp vertex and the two allocations from processed inputs.

    The solver nominates tight inequalities. An inconsistent or rank-deficient
    candidate basis fails. All primal, optimality and endpoint checks below
    use rational arithmetic, including the normalization of the signal.
    """
    from continuation import DT, LP, case, np, rc, replay, rollout, solve

    cap, dem, shape, _f = case(src, 13, replay.REGIMES[0])
    y, w, s, _opt, _res = rc.new_model(LP, "ramp", solve, [], DT)(cap).project(
        dem, shape
    )
    n, T = cap.shape
    d = [F(float(v)) for v in dem]
    c = [[F(float(v)) for v in row] for row in cap]
    signal = [F(float(v)) for v in shape]
    signal = [v * sum(d) / sum(signal) for v in signal]
    a, b, h = 22, 23, 24
    rank = lambda slots: sum(min(d[i], sum(c[i][t] for t in slots)) for i in range(n))
    V = rank(range(a - 1, T))
    R = rank(range(a, T))
    L = rank([a, b])
    z = V - R
    M = (2 * z - L) / 3
    r_c = F(3.328)
    on = [sum(c[i][t] for i in range(n)) for t in range(T)]
    # A certificate of the minimum maximum ramp (in half-hour energy).
    # Any primary minimizer must take V over [a-1,T), hence at least z
    # at a-1. If consecutive changes are bounded by m, then p[a]+p[b]
    # is at least 2*z-3*m and at most the two-slot rank L. The schedule
    # below attains the lower bound M=(2*z-L)/3.
    free = {}
    x = [[F(0)] * T for i in range(n)]
    for i in range(n):
        for t in range(T):
            if abs(w[i, t]) < 1e-8:
                continue
            if abs(w[i, t] - cap[i, t]) < 1e-8:
                x[i][t] = c[i][t]
            else:
                free[i, t] = len(free)
    fixed = [sum(col) for col in zip(*x)]
    eqs = []
    for j in range(n):
        eqs.append(({v: 1 for (i, t), v in free.items() if i == j}, d[j] - sum(x[j])))

    def eq(coeff, value):
        eqs.append(
            (
                {v: coeff[t] for (i, t), v in free.items() if t in coeff},
                value - sum(fixed[t] * coef for t, coef in coeff.items()),
            )
        )

    for t in range(T):
        if abs(y[t] - s[t]) < 1e-8:
            eq({t: 1}, signal[t])
        if t and abs(abs(y[t] - y[t - 1]) - float(M)) < 1e-8:
            eq({t: 1, t - 1: -1}, M if y[t] > y[t - 1] else -M)
    eq({t: 1 for t in range(21, T)}, V)
    eq({t: 1 for t in range(22, T)}, R)
    eq({a: 1, b: 1}, L)
    # Reconstruct a physical witness and check *all* constraints. The
    # proximity checks only identify the computed plan in the release.
    vals = solve_rational(len(free), eqs)
    for (i, t), j in free.items():
        x[i][t] = vals[j]
    assert [sum(row) for row in x] == d
    assert all(0 <= x[i][t] <= c[i][t] for i in range(n) for t in range(T))
    p = [sum(col) for col in zip(*x)]
    delta = max(abs(float(p[t]) - y[t]) for t in range(T))
    assert delta < 1e-8
    assert sum(p[21:]) == V and sum(p[22:]) == R
    assert p[21:24] == [z, z - M, z - 2 * M]
    # No feasible plan can reduce the total shortfall below the signal
    # on [a-1,T) minus its maximum feasible energy. The total demands
    # equal the signal integral, so the L1 lower bound is twice that gap.
    assert sum(signal) == sum(d)
    assert sum(abs(u - v) for u, v in zip(p, signal)) == 2 * (sum(signal[21:]) - V)
    assert max(abs(p[t] - p[t - 1]) for t in range(1, T)) == M
    assert all(u > v for u, v in zip(signal[b:], on[b:]))
    assert all(d[i] <= sum(c[i]) for i in range(n))
    assert all(c[i][a] > 0 or not any(c[i][b:]) for i in range(n))
    last = [max(j for j, v in enumerate(row) if v > 0) for row in c]
    [j] = [i for i in range(n) if last[i] >= h]

    def dispatch(r, t, mode):
        """Reconstruct an LLF or latest-deadline-first allocation exactly."""
        bottom = [max(0, u - sum(row[t + 1 :])) for u, row in zip(r, c)]
        top = [min(u, row[t]) for u, row in zip(r, c)]
        key = lambda i: (
            (-last[i], i) if mode == "ldf" else ((last[i] - t + 1) * r_c - r[i], i)
        )
        left = p[t] - sum(bottom)
        assert left >= 0
        for i in sorted(range(n), key=key):
            v = min(left, top[i] - bottom[i])
            assert v >= 0
            bottom[i] += v
            left -= v
        assert left == 0
        return bottom

    # The recorded portfolio choice at t agrees with one LDF action.
    # This identity is checked against the recorded dispatch below.
    llf, _, port = rollout(cap, dem, y, np.full(n, 3.328), replay.METHODS)
    r = d.copy()
    for t in range(a):
        col = dispatch(r, t, "llf")
        assert max(abs(float(u) - v) for u, v in zip(col, llf[t])) < 1e-8, (t, "llf")
        assert max(abs(float(u) - v) for u, v in zip(col, port[t])) < 1e-8, (
            t,
            "portfolio",
        )
        r = [u - v for u, v in zip(r, col)]
    assert sum(r) == R and r == [min(d[i], sum(c[i][a:])) for i in range(n)]
    assert r[j] == d[j] and c[j][a] == c[j][b] == r_c
    # Equalities here depend on the full horizon, not on restricting
    # individual allocations to the LLF prefix used as one witness.
    lo, hi = R - L, rank([a] + list(range(h, T))) - p[a]
    diff = on[a] - p[a]
    entries = [dispatch(r, a, mode) for mode in ("ldf", "llf")]
    assert entries[0][j] == r_c
    assert all(entries[1][i] == c[i][a] for i in range(n) if i != j)
    small, large = [r[j] - v[j] for v in entries]
    assert small - r_c == lo and large == hi and large - small == diff
    assert large - r_c < small
    assert p[h:] and sum(p[h:]) == lo
    for action, quantity, cmp in zip(entries, [lo, hi], [port, llf]):
        assert max(abs(float(u) - v) for u, v in zip(action, cmp[a])) < 1e-8
        rest = [u - v for u, v in zip(r, action)]
        final = [u - int(i == j) * quantity for i, u in enumerate(rest)]
        assert all(0 <= val <= c[i][b] for i, val in enumerate(final))
        assert sum(final) + quantity == sum(p[b:])
        tail = []
        for t in range(T - 1, h - 1, -1):
            part = min(quantity, c[j][t])
            quantity -= part
            tail.append(part)
        assert quantity == 0
        endpoint = p[:b] + [sum(final)] + tail[::-1]
        assert sum(abs(u - v) for u, v in zip(endpoint, signal)) == 2 * (
            sum(signal[21:]) - V
        )
    assert hi - lo == r_c + diff and diff > sum(on[h:]) / 25
    assert diff < r_c * 52 / 50
    return {
        "rank_1730": V,
        "rank_1800": R,
        "rank_1800_1830": L,
        "rank_1800_tail": rank([a] + list(range(h, T))),
        "energy_1730": p[21],
        "energy_1800": p[a],
        "energy_1830": p[b],
        "total_from_1730": sum(p[21:]),
        "total_from_1800": sum(p[22:]),
        "ramp": M,
        "online_1800": on[a],
        "online_after_1900": sum(on[h:]),
        "port_limit": r_c,
        "site_limit": 52 * r_c,
        "tail_min": lo,
        "tail_max": hi,
        "overlap": small - (large - r_c),
        "online_margin": diff - sum(on[h:]) / 25,
        "site_margin": r_c * 52 / 50 - diff,
        "l1": 2 * (sum(signal[21:]) - V),
        "signal_from_1730": sum(signal[21:]),
    }


def audit(x, replay):
    """Check the identities, threshold tests and published numerical values."""
    v = x["rank_1730"]
    r = x["rank_1800"]
    l = x["rank_1800_1830"]
    c = x["port_limit"]
    p = x["energy_1800"]
    z = x["energy_1730"]
    step = x["ramp"]
    delta = x["online_1800"] - p
    assert r == x["total_from_1800"] and v == x["total_from_1730"]
    assert x["l1"] == 2 * (x["signal_from_1730"] - v) > 0
    assert z == v - r and step == (2 * z - l) / 3 > 0
    assert p == z - step and x["energy_1830"] == p - step
    assert p + x["energy_1830"] == l and x["site_limit"] == 52 * c
    lower = x["tail_min"]
    upper = x["tail_max"]
    assert lower == r - l and upper == x["rank_1800_tail"] - p
    assert upper - lower - c == delta
    assert lower + c - (upper - c) == x["overlap"] > 0
    w = x["online_after_1900"]
    assert x["online_margin"] == delta - w / 25 > 0
    assert x["site_margin"] == x["site_limit"] / 50 - delta > 0

    def agrees(a, b):
        assert abs(float(a) - float(b)) < 1e-8

    agrees(l, replay["rank_1800_1830_kwh"])
    agrees(x["rank_1800_tail"], replay["rank_1800_tail_kwh"])
    agrees(p, replay["ramp_kwh"][0])
    agrees(x["energy_1830"], replay["ramp_kwh"][1])
    agrees(x["online_1800"], replay["online_kwh"][0])
    agrees(c, replay["limit_1830_kwh"])
    agrees(x["site_limit"], replay["site_kwh"])
    agrees(r, sum(replay["ramp_kwh"]))
    agrees(w, sum(replay["online_kwh"][2:]))
    agrees(lower, sum(replay["ramp_kwh"][2:]))
    agrees(upper, sum(replay["alternative_kwh"][2:]))
    agrees(lower + c, replay["remaining_kwh"][0])
    agrees(upper, replay["remaining_kwh"][1])
    agrees(50 * delta / w, replay["joint_minimum_pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Processed workday input directory")
    parser.add_argument("--certificate", type=Path, default=HERE / "evening_exact.json")
    parser.add_argument(
        "--write", type=Path, help="Save a new aggregate certificate with --source"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")
    measured = json.loads((HERE / "evening.json").read_text("utf8"))
    if args.write:
        if not args.source:
            parser.error("--write requires --source")
        exact = reconstruct(args.source)
        audit(exact, measured)
        with args.write.open("x", encoding="utf8", newline="\n") as out:
            out.write(
                json.dumps(
                    {k: str(v) for k, v in exact.items()}, sort_keys=True, indent=2
                )
                + "\n"
            )
    else:
        exact = {
            k: F(v) for k, v in json.loads(args.certificate.read_text("utf8")).items()
        }
        audit(exact, measured)
        if args.source:
            assert reconstruct(args.source) == exact
    print(
        "Ramp and the two coverage intervals satisfy the aggregate identities exactly."
    )
    if args.source:
        print(
            "Reconstructed the primary and secondary optimum and both dispatch choices from the input."
        )
