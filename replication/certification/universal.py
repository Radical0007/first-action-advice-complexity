"""Exact certificate of whether zero advice covers the entire continuous plan set.
Inputs in 10^-4 units. First powers and cut comparisons use 10^-10 units.
Only the eight fleets with a feasible singleton at training are unresolved by the
training lower bounds. No validation examples are used to fit a replacement.
"""

import csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

here = Path(__file__).resolve().parent
data = here.parent / "experiments" / "menus" / "results"
out = here / "universal"
out.mkdir(exist_ok=True)
if not __debug__:
    raise RuntimeError("Run the checks with standard Python and no optimization flags.")
U = 10**4
S = 10**6
D = 10**12


def load(tag):
    with np.load(data / (tag + ".npz")) as z:
        c, d = [np.rint(z[x] * U).astype(np.int64) for x in ("c", "d")]
        e = z["ends"]
        p = int(z["train"][0, 0])
    with np.load(data / "certificates" / (tag + ".npz")) as z:
        x = z["fixed"][0]
        assert z["frozen"].shape[0] == 1
    assert int(c.sum()) * int(e.max() + 1) * S * 100 < 10**18 and 2 <= e.max() <= 24
    return c, d, e, p, x


def separate(c, d, e, p, x):
    # The two choices of b correspond to W(J), W(complement).
    assert (
        (x >= S * np.maximum(0, d - e * c)).all()
        and (x <= S * np.minimum(c, d)).all()
        and x.sum() == p * S
    )
    # For a prefix of t slots with k selected we keep undominated pairs
    # of 50*(free_rank_i-fixed_rank) - W_b, summed over departures so far.
    result = []
    size = 0
    for b in [0, 1]:
        states = [[(0, 0, 0)]]
        for t in range(1, int(e.max()) + 1):
            mask = e == t
            v = c[mask] * S
            z = d[mask] * S
            a = x[mask]
            k = np.arange(t + 1)[:, None]
            fixed = np.minimum(k * v, z - a).sum(axis=1)
            da = 50 * (np.minimum(k * v, z).sum(axis=1) - fixed)
            db = 50 * (np.minimum((k + 1) * v, z).sum(axis=1) - a.sum() - fixed)
            assert (da >= 0).all() and (db >= 0).all()
            w = (t - k[:, 0] if b else k[:, 0]) * v.sum()
            new = []
            for j in range(t + 1):
                u, vv = int(da[j] - w[j]), int(db[j] - w[j])
                f = states[j] if j < t else []
                g = [(a, h, q | (1 << (t - 1))) for a, h, q in states[j - 1]] if j else []
                best = -(10**30)
                kept = []
                for a1, a2, q in sorted(f + g, reverse=True):
                    if a2 <= best:
                        continue
                    best = a2
                    kept.append((a1 + u, a2 + vv, q))
                size = max(size, len(kept))
                new.append(kept)
            states = new
        for j, st in enumerate(states):
            if j == 0 or j == len(states) - 1:
                continue
            result.append(max((min(h, v), q) for h, v, q in st))
    return sorted(result, reverse=True), size


def cut(c, d, e, p, q):
    k = np.array([(q & ((1 << int(t)) - 1)).bit_count() for t in e])
    m = d // c
    a = int(np.minimum(k * c, d).sum())
    b = int(np.minimum((k + 1) * c, d).sum()) - p
    w = min(int(k @ c), int((e - k) @ c))
    assert w > 0
    return list(map(int, k >= m)) + [-int(z) for z in (k == m)], w, a - min(a, b)


def problem(c, d, e, p, Q):
    n = len(c)
    r = d % c
    # Rows: y_i <= a_i. For each cut q, sum a_i - sum y_i - eta W <= const.
    rows = [
        ([-int(i == j) for i in range(n)] + [int(i == j) for i in range(n)], 0, 0) for j in range(n)
    ]
    rows.extend(cut(c, d, e, p, int(q)) for q in Q)
    lo = [int(v) for v in np.maximum(0, d - e * c)] + [0] * n
    hi = [int(v) for v in np.minimum(c, d)] + list(map(int, r))
    return rows, lo, hi


def solve(c, d, e, p, Q):
    rows, lo, hi = problem(c, d, e, p, Q)
    n = len(c)
    f = np.r_[np.zeros(2 * n), 1.0]
    A = np.array([g + [-w / U] for g, w, h in rows])
    b = np.array([h / U for _, _, h in rows])
    eq = [1] * n + [0] * (n + 1)
    res = linprog(
        f,
        A,
        b,
        [eq],
        [p / U],
        bounds=list(zip(np.array(lo) / U, np.array(hi) / U)) + [(0, 1)],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    assert res.success, res.message
    y = int(round(res.eqlin.marginals[0] * D))
    v = [min(0, int(round(u * D))) for u in res.ineqlin.marginals]
    x = np.clip(
        np.rint(res.x[:n] * (U * S)).astype("int64"),
        np.array(lo[:n], dtype="int64") * S,
        np.array(hi[:n], dtype="int64") * S,
    )
    diff = p * S - int(x.sum())
    x[
        np.argmax(
            np.array(hi[:n], dtype="int64") * S - x
            if diff >= 0
            else x - np.array(lo[:n], dtype="int64") * S
        )
    ] += diff
    return x, y, v


def bound(c, d, e, p, Q, y, v):
    n = len(c)
    rows, lo, hi = problem(c, d, e, p, Q)
    assert max(v) <= 0 and len(v) == len(rows)
    total = p * y
    coeff = [-y] * n + [0] * n
    end = U * D
    for (g, w, h), z in zip(rows, v, strict=True):
        total += h * z
        coeff = [a - bi * z for a, bi in zip(coeff, g, strict=True)]
        end += w * z
    total += sum(min(l * b, u * b) for l, u, b in zip(lo, hi, coeff, strict=True)) + min(0, end)
    return int(total)


def run(tag):
    c, d, e, p, x = load(tag)
    Q = []
    summary = {"fleet": tag}
    for i in range(501):
        worst, size = separate(c, d, e, p, x)
        if i == 0:
            summary.update(
                initial_pass=worst[0][0] <= 0, initial_gap=worst[0][0], initial_subset=worst[0][1]
            )
        if worst[0][0] <= 0:
            cert = {"x": list(map(int, x)), "max_signed_gap": worst[0][0]}
            summary.update(sufficient=True)
            break
        old = len(Q)
        Q.extend(sorted({q for w, q in worst if w > 0} - set(Q)))
        assert len(Q) > old
        x, y, v = solve(c, d, e, p, Q)
        lb = bound(c, d, e, p, Q, y, v)
        if 50 * lb > U * D:
            cert = {"cuts": Q, "dual_eq": y, "dual_ub": v, "numerator": lb, "denominator": U * D}
            summary.update(sufficient=False, lower_bound=lb / (U * D))
            break
    else:
        raise RuntimeError(tag)
    summary.update(iterations=i + 1, cut_count=len(Q))
    print(summary, flush=True)
    (out / (tag + ".json")).write_text(json.dumps(cert, indent=1) + "\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    with (data / "fleets.csv").open(encoding="utf8") as f:
        tags = [
            r["fleet"] for r in csv.DictReader(f) if r["split"] == "new" and r["entries"] == "1"
        ]
    assert len(tags) == 8
    summary = [run(tag) for tag in tags]
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
