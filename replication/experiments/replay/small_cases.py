"""Exhaustive controls for the workplace coverage algorithm and a direct LP."""

import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from continuation import LP
from opening import NOMINAL, Fit, Opening, case
from scipy import sparse as sp
from scipy.optimize import linprog


def toy(seed):
    rng = np.random.default_rng(seed)
    n, t = rng.integers(3, 10), rng.integers(4, 9)
    c = np.zeros((n, t))
    d = []
    for i in range(n):
        a = 0 if i < 3 else rng.integers(0, t - 1)
        b = rng.integers(a + 1, t)
        c[i, a : b + 1] = 1
        c[i, a] = rng.integers(1, 9) / 8
        c[i, b] = rng.integers(1, 9) / 8
        d.append(int(rng.integers(1, int(c[i].sum() * 8) + 1)) / 8)
    d = np.array(d)
    lo = np.maximum(0, d - c[:, 1:].sum(axis=1))
    hi = np.minimum(c[:, 0], d)
    a = lo + (hi - lo) * (rng.integers(1, 8) / 8)
    p = a.sum()
    f = Opening(c, d, p, 1.0)
    x = [f.units(a[i]) for i in f.open]
    direct = {}
    d0 = Fraction(0)
    for v in product((0, 1), repeat=t - 1):
        r = c[:, 1:] @ np.array(v)
        mask = sum(k << j for j, k in enumerate(v))
        R = min(np.minimum(d, r).sum(), np.minimum(d, r + c[:, 0]).sum() - p)
        w = min(r.sum(), (c[:, 1:].sum() - r.sum()))
        v = R - np.minimum(d - a, r).sum()
        assert R == f.rank(mask) / f.scale
        if w:
            d0 = max(d0, Fraction(v) / Fraction(w))
        g = f.units(v) * 50 - f.units(w)
        if g > 0:
            direct[mask] = g
    assert f.worst(x) == d0 and f.all_failures(x) == direct
    # A full LP over slot masks and vehicle subsets, no threshold formula.
    if seed < 40:
        A = []
        B = []
        for v in product((0, 1), repeat=t - 1):
            r = c[:, 1:] @ np.array(v)
            R = min(np.minimum(d, r).sum(), np.minimum(d, r + c[:, 0]).sum() - p)
            w = min(r.sum(), (c[:, 1:].sum() - r.sum()))
            later = sum(min(d[i], r[i]) for i in range(n) if i not in f.open)
            for h in product((0, 1), repeat=f.n):
                A.append([*h, -w])
                B.append(later + sum(d[i] if flag else r[i] for i, flag in zip(f.open, h)) - R)
        opt = linprog(
            [0] * f.n + [1],
            A_ub=A,
            b_ub=B,
            A_eq=[[1] * f.n + [0]],
            b_eq=[p],
            bounds=list(zip(lo[f.open], hi[f.open])) + [(0, None)],
            method="highs-ipm",
        )
        low, up = Fit(f).run()
        assert opt.success and low - 1e-7 <= opt.fun <= up + 1e-7
    return 2 ** (t - 1)


def physical(c, d, p0):
    n, t = c.shape
    x, y = np.nonzero(c)
    s = len(x)
    rows = sp.csr_matrix((np.ones(s), (x, np.arange(s))), shape=(n, s))
    cols = sp.csr_matrix((np.ones(s), (y, np.arange(s))), shape=(t, s))
    bounds = list(zip(np.zeros(s), c[x, y]))
    eq = sp.vstack([rows, cols[0]], format="csr")
    b = np.r_[d, p0]
    schedules = []
    for block in ([1], [20, 21, 22]):
        res = linprog(
            -np.isin(y, block).astype(float), A_eq=eq, b_eq=b, bounds=bounds, method="highs-ipm"
        )
        assert res.success and np.max(abs(eq @ res.x - b)) < 1e-8
        schedules.append(cols @ res.x)
    pair = sp.block_diag([eq, eq], format="csr")
    first = sp.eye(s, format="csr")[y == 0]
    eq2 = sp.vstack([pair, sp.hstack([first, -first])], format="csr")
    eq2 = sp.hstack([eq2, sp.csr_matrix((eq2.shape[0], 1))], format="csr")
    powers = sp.block_diag([cols, cols], format="csr")
    ub = sp.hstack(
        [sp.vstack([powers, -powers]), -np.tile(c.sum(axis=0), 4)[:, None]], format="csr"
    )
    total = np.hstack(schedules)
    beq = np.r_[b, b, np.zeros(first.shape[0])]
    b2 = np.r_[total, -total]
    best = linprog(
        np.r_[np.zeros(2 * s), 1],
        A_eq=eq2,
        b_eq=beq,
        A_ub=ub,
        b_ub=b2,
        bounds=bounds * 2 + [(0, None)],
        method="highs-ipm",
    )
    conflict = linprog(
        np.zeros(2 * s + 1),
        A_eq=eq2,
        b_eq=beq,
        A_ub=ub,
        b_ub=b2,
        bounds=bounds * 2 + [(0, 0.02)],
        method="highs-ipm",
    )
    assert best.success and conflict.status == 2 and abs(best.fun - 0.0252831914603192) < 1e-8
    assert max(np.max(abs(eq2 @ best.x - beq)), np.max(ub @ best.x - b2)) < 1e-7
    return {
        "pair_minimax_percent": 100 * best.fun,
        "at_2_percent": "infeasible",
        "optimized_energy": [float(schedules[0][1]), float(sum(schedules[1][20:23]))],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path)
    opt = ap.parse_args()
    print("320 fleets,", sum(toy(i) for i in range(320)), "subsets and 40 full LPs passed.")
    if opt.source:
        cap, d, shape, _ = case(opt.source, 3, NOMINAL)
        p0 = LP(cap).project(d, shape)[0][0]
        print(physical(cap, d, p0))
