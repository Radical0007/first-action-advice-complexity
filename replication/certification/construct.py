"""Recover public cover witnesses and integer lower bounds.
These retrospective adjustments never enter the frozen validation analysis.
"""

import csv, json
from itertools import combinations
import numpy as np
from universal import S, U, D, here, solve, bound, cut, problem
from pairs import rank, th, instance, test

from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def width(c, d, e, p, q):
    k = np.array([(q & ((1 << int(t)) - 1)).bit_count() for t in e])
    return min(int(k @ c), int((e - k) @ c))


def pairLP(c, d, e, p, seed, pool, band=0.019999, verbose=False):
    n = len(c)
    cols = 2 * n
    rows, lo, hi = problem(c, d, e, p, [])
    A = np.zeros((len(rows), 2 * n))
    for i, (row, _, _) in enumerate(rows):
        A[i] = row
    # vectors for blocks of (a,y), (b,z), |a-a0|, |b-b0|
    size = 6 * n
    eq = np.zeros((2, size))
    eye = np.eye(n)
    values = np.zeros((len(pool) + len(rows) * 2 + 4 * n, size))
    rhs = np.zeros(values.shape[0])
    for j in range(2):
        idx = slice(j * cols, j * cols + n)
        eq[j, idx] = 1.0
        values[j * n : (j + 1) * n, j * cols : (j + 1) * cols] = A
        for sign in (1, -1):
            k = 2 * n + (2 * j + int(sign == 1)) * n
            values[k : k + n, idx] = eye * sign
            values[k : k + n, 4 * n + j * n : 4 * n + j * n + n] = -eye
            rhs[k : k + n] = sign * seed[j] / (S * U)
    for l, (q, r) in enumerate(pool):
        i = 6 * n + l
        # q or r may be 0 for a one-sided cut, the other set then empty.
        rq, wq, dq = cut(c, d, e, p, q) if q else (0, 0, 0)
        rr, wr, dr = cut(c, d, e, p, r) if r else (0, 0, 0)
        values[i, :cols] = rq if q else 0
        values[i, cols : 2 * cols] = rr if r else 0
        extra = (
            rank(c, d, e, p, q)
            + rank(c, d, e, p, r)
            - rank(c, d, e, p, q | r)
            - rank(c, d, e, p, q & r)
        )
        assert extra >= 0
        rhs[i] = (dq + dr + extra + band * (wq + wr)) / U
    res = linprog(
        np.r_[np.zeros(4 * n), np.ones(2 * n)],
        csr_matrix(values),
        rhs,
        eq,
        [p / U] * 2,
        bounds=list(zip(np.array(lo + lo) / U, np.array(hi + hi) / U)) + [(0, None)] * (2 * n),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not res.success:
        return None
    x = np.rint(np.stack([res.x[:n], res.x[cols : cols + n]]) * S * U).astype("int64")
    low, high = S * np.maximum(0, d - e * c), S * np.minimum(c, d)
    for a in x:
        diff = p * S - int(a.sum())
        a[np.argmax(high - a if diff >= 0 else a - low)] += diff
        assert a.sum() == p * S and (a >= low).all() and (a <= high).all()
    return x


def trioLP(c, d, e, p, seed, pool, band=0.019999, verbose=False):
    n = len(c)
    cols = 2 * n
    rows, lo, hi = problem(c, d, e, p, [])
    A = np.zeros((len(rows), 2 * n))
    for i, (row, _, _) in enumerate(rows):
        A[i] = row
    size = 9 * n
    eq = np.zeros((3, size))
    eye = np.eye(n)
    values = np.zeros((len(pool) + size, size))
    rhs = np.zeros(values.shape[0])
    for j in range(3):
        idx = slice(j * cols, j * cols + n)
        eq[j, idx] = 1.0
        values[j * n : (j + 1) * n, j * cols : (j + 1) * cols] = A
        for sign in (1, -1):
            k = 3 * n + (2 * j + int(sign == 1)) * n
            values[k : k + n, idx] = eye * sign
            values[k : k + n, 6 * n + j * n : 6 * n + j * n + n] = -eye
            rhs[k : k + n] = sign * seed[j] / (S * U)
    for l, (q, r, side) in enumerate(pool):
        i = size + l
        rq, wq, dq = cut(c, d, e, p, q) if q else (0, 0, 0)
        rr, wr, dr = cut(c, d, e, p, r) if r else (0, 0, 0)
        values[i, :cols] = rq if q else 0
        values[i, (side + 1) * cols : (side + 2) * cols] = rr if r else 0
        extra = (
            rank(c, d, e, p, q)
            + rank(c, d, e, p, r)
            - rank(c, d, e, p, q | r)
            - rank(c, d, e, p, q & r)
        )
        assert extra >= 0
        rhs[i] = (dq + dr + extra + band * (wq + wr)) / U
    res = linprog(
        np.r_[np.zeros(6 * n), np.ones(3 * n)],
        csr_matrix(values),
        rhs,
        eq,
        [p / U] * 3,
        bounds=list(zip(np.array(lo * 3) / U, np.array(hi * 3) / U)) + [(0, None)] * (3 * n),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not res.success:
        return None
    x = np.rint(np.stack([res.x[i * cols : i * cols + n] for i in range(3)]) * S * U).astype(
        "int64"
    )
    low, high = S * np.maximum(0, d - e * c), S * np.minimum(c, d)
    for a in x:
        diff = p * S - int(a.sum())
        a[np.argmax(high - a if diff >= 0 else a - low)] += diff
        assert a.sum() == p * S and (a >= low).all() and (a <= high).all()
    return x


adjustments = {
    "A104": [(0, 16776711), (0, 16772870), (6, 0), (16777184, 0)],
    "A105": [(0, 16777128), (0, 7), (16777212, 0)],
    "A108": [(502, 0)],
    "A110": [(16777176, 0), (16777030, 0), (7864296, 0), (0, 232)],
    "A111": [(16777212, 0)],
    "A115": [(60, 0)],
    "B110": [(0, 16777180)],
    "B119": [(0, 12582860), (0, 16777164)],
    "A112": [(16777200, 0)],
    "A117": [(0, 13238399), (0, 127)],
}
triple = [
    (0, 2054, 1),
    (0, 6, 1),
    (16772871, 0, 1),
    (16774919, 0, 1),
    (16774926, 0, 1),
    (16776327, 0, 1),
    (16776455, 0, 1),
    (0, 1030, 1),
    (16776711, 0, 1),
    (10354815, 0, 1),
    (0, 8412150, 1),
]
nested = [(6, 16777110), (31, 10354815), (12581112, 16777208)]

dest = here / "continuum"
dest.mkdir(exist_ok=True)


def lower_triple():
    c, d, e, p, _ = instance("A106")
    R = lambda j: rank(c, d, e, p, j)
    # Construct each plan greedily, taking the small set first, then the
    # rest of the large set, then the remaining slots. Store slot 0 first.
    plans = []
    for j, k in nested:
        assert (j & k) == j
        order = sorted(
            range(int(e.max())), key=lambda l: (0 if j >> l & 1 else 1 if k >> l & 1 else 2, l)
        )
        plan = [p] + [0] * int(e.max())
        q = 0
        for i in order:
            t = q | (1 << i)
            plan[i + 1] = R(t) - R(q)
            q = t
        assert min(plan) >= 0 and sum(plan) == d.sum()
        plans.append(plan)
    cert = []
    for i, j in combinations(range(3), 2):
        Q = sorted(set(nested[i] + nested[j]))
        _, y, v = solve(c, d, e, p, Q)
        num = bound(c, d, e, p, Q, y, v)
        assert 50 * num > U * D
        cert.append(
            dict(pair=[i, j], cuts=Q, dual_eq=y, dual_ub=v, numerator=num, denominator=U * D)
        )
    (dest / "three_plans.json").write_text(
        json.dumps(dict(nested=nested, plans=plans, dual=cert), indent=1) + "\n", encoding="utf8"
    )


def run(tag):
    c, d, e, p, seed = instance(tag)
    n = len(seed)
    j, k = None, None
    if n == 1:
        record = json.loads((here / "universal" / (tag + ".json")).read_text())
        if "x" in record:
            A = np.array([record["x"]], np.int64)
        else:
            assert 50 * record["numerator"] > record["denominator"]
            A = pairLP(c, d, e, p, np.repeat(seed, 2, axis=0), adjustments[tag])
        summ = json.loads((here / "universal" / "summary.json").read_text())
        single = next(d0 for d0 in summ if d0["fleet"] == tag)
        original = single["initial_pass"]
        if not original:
            j = single["initial_subset"]
    else:
        status, info = test(c, d, e, p, seed)
        original = status == "cover"
        if original:
            A = seed
        else:
            j, k = status, info
            a = th(c, d, e, p, seed[0], j)
            b = th(c, d, e, p, seed[1], k)
            R = lambda l: rank(c, d, e, p, l) * 50 * S
            assert R(j) > a and R(k) > b and R(j & k) + R(j | k) > a + b
            if tag == "A106":
                A = trioLP(c, d, e, p, seed[[1, 0, 0]], triple, band=0.0199999)
            else:
                A = pairLP(c, d, e, p, seed, adjustments[tag])
    if len(A) == 2:
        if test(c, d, e, p, A)[0] != "cover":
            raise ValueError("Invalid pair " + tag)
    if len(A) == 3:
        for h in (0, 1):
            if test(c, d, e, p, A[[0, 1 + h]], rule=(3, 1, h))[0] != "cover":
                raise ValueError("Invalid triple " + tag)
    (dest / (tag + ".json")).write_text(
        json.dumps(A.tolist(), separators=(",", ":")) + "\n", encoding="utf8"
    )
    return dict(
        fleet=tag,
        training_min=n,
        rounded_original_covers_all=int(original),
        failed_cut_1=j,
        failed_cut_2=k,
        universal_min=len(A),
        bits=(len(A) - 1).bit_length(),
    )


if __name__ == "__main__":
    lower_triple()
    results = [run(group + str(j)) for group in "AB" for j in range(100, 120)]
    with (dest / "cover.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(
        "Minimum sizes 1,2,3:", [sum(z["universal_min"] == n for z in results) for n in (1, 2, 3)]
    )
    print(
        "Unchanged menus covering the entire plan set:",
        sum(z["rounded_original_covers_all"] for z in results),
    )
