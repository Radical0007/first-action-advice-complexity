"""Independent integer verification for the 40 continuous-menu instances.
Python 3.11+, NumPy. Run python -B verify_pairs.py from any directory.
"""

import csv
from functools import lru_cache
from collections import deque, Counter
from itertools import combinations, product
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import numpy as np

HOME = Path(__file__).resolve().parent
BASE = HOME.parents[1]
DATA = BASE / "experiments" / "menus" / "results"
CERT = HOME.parent / "continuum"
S = 10**6
HASH = {}


def need(ok, *context):
    if not ok:
        raise ValueError(context)


def source(path):
    HASH[path.relative_to(BASE).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read(path):
    return json.loads(source(path).read_text(encoding="utf8"))


def records(path):
    with source(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tick(v):
    b = round(float(v) * 10**4)
    need(b / 10**4 == float(v), "off-grid input")
    return b


class Fleet:
    def __init__(self, tag):
        self.tag = tag
        with np.load(source(DATA / (tag + ".npz")), allow_pickle=False) as z:
            need(z["ends"].dtype.kind in "iu" and z["train"].dtype.kind in "iu", "integral archive")
            self.ev = list(
                zip(map(tick, z["c"]), map(tick, z["d"]), map(int, z["ends"]), strict=True)
            )
            self.p = tick(z["p0"].item())
            self.train = z["train"].tolist()
            need(all(row[0] == self.p for row in self.train), tag, "training p0")
            # Hint only. Real feasibility and mutual incompatibility use integer networks.
            self.hints = np.flatnonzero(
                np.any(z["eq_dual"][1:].reshape(len(self.train), -1) != 0, axis=1)
            ).tolist()
        self.T = max(t for v, b, t in self.ev)
        self.C = [sum(v for v, b, t in self.ev if t >= s) for s in range(self.T + 1)]
        need(
            len(self.ev) == 100
            and self.T <= 24
            and all(v > 0 and 0 <= b <= (t + 1) * v and t >= 0 for v, b, t in self.ev),
            tag,
        )
        need(4000 * S * sum(self.C) < 2**63, tag, "int64 bound")
        with np.load(source(DATA / "certificates" / (tag + ".npz")), allow_pickle=False) as z:
            self.frozen = z["frozen"].tolist()
        self.menu = read(CERT / (tag + ".json"))
        for x in self.menu + self.frozen:
            need(
                len(x) == len(self.ev)
                and sum(x) == S * self.p
                and all(
                    type(a) is int and S * max(0, b - t * v) <= a <= S * min(v, b)
                    for a, (v, b, t) in zip(x, self.ev)
                ),
                tag,
                "invalid allocation",
            )

    def rank(self, mask):
        A = B = 0
        for v, b, t in self.ev:
            k = (mask & ((1 << t) - 1)).bit_count()
            A += min(k * v, b)
            B += min((k + 1) * v, b)
        return min(A, B - self.p)

    def threshold(self, x, mask):
        w = wc = fixed = 0
        for a, (v, b, t) in zip(x, self.ev):
            k = (mask & ((1 << t) - 1)).bit_count()
            w += k * v
            wc += (t - k) * v
            fixed += min(k * v * S, b * S - a)
        return 50 * fixed + min(w, wc) * S

    def gaps(self, pair, J, K):
        need(0 <= J < 1 << self.T and 0 <= K < 1 << self.T, "mask")
        a, b = self.threshold(pair[0], J), self.threshold(pair[1], K)
        return [
            50 * S * self.rank(J) - a,
            50 * S * self.rank(K) - b,
            50 * S * (self.rank(J & K) + self.rank(J | K)) - a - b,
        ]


# At depth t use counts (|J|,|K|,|I|), I=intersection, U=union.
# Edge labels mark the next slot. No scores are assigned at departure nodes.
LABELS = ((0, 0), (1, 1), (0, 1), (1, 0))


@lru_cache(None)
def lattice(T):
    levels = []
    for t in range(T + 1):
        keys = [
            (j, k, i)
            for j in range(t + 1)
            for k in range(t + 1)
            for i in range(max(0, j + k - t), min(j, k) + 1)
        ]
        levels.append(keys)
    edges = []
    for t in range(T):
        dst = {z: q for q, z in enumerate(levels[t + 1])}
        edges.append(
            np.array(
                [[dst[j + a, k + b, i + a * b] for j, k, i in levels[t]] for a, b in LABELS],
                dtype=np.int32,
            )
        )
    return [np.asarray(z, dtype=np.int32) for z in levels], edges


def increments(f, pair):
    # Each chosen slot adds the marginal at the number of earlier selections.
    # The rank branch with slot zero included starts at R({0}) - p0.
    x, y = pair
    initial = 50 * S * (sum(min(v, b) for v, b, t in f.ev) - f.p)
    base = np.array([0, initial, 0, initial, 0, initial, initial, 2 * initial], dtype=np.int64)
    levels, edges = lattice(f.T)
    layers = []
    for t in range(f.T):
        # t future slots processed, the next slot has index t+1.
        idx = [h for h, (_, _, end) in enumerate(f.ev) if end > t]
        v = np.array([f.ev[h][0] * S for h in idx], dtype=np.int64)
        d = np.array([f.ev[h][1] * S for h in idx], dtype=np.int64)
        used = np.arange(t + 2, dtype=np.int64)[:, None] * v

        def gain(z):
            return 50 * np.clip(z - used, 0, v).sum(axis=1)

        r = gain(d)
        fx = gain(d - np.asarray(x, dtype=np.int64)[idx])
        fy = gain(d - np.asarray(y, dtype=np.int64)[idx])
        j, k, i = levels[t].T
        u = j + k - i
        block = np.empty((4, len(j), 8), dtype=np.int64)
        for h, (a, b) in enumerate(LABELS):
            first = a * fx[j]
            second = b * fy[k]
            block[h, :, 0] = a * r[j] - first
            block[h, :, 1] = a * r[j + 1] - first
            block[h, :, 2] = b * r[k] - second
            block[h, :, 3] = b * r[k + 1] - second
            for l, (m, n) in enumerate(product((0, 1), repeat=2)):
                block[h, :, 4 + l] = (a & b) * r[i + m] + (a | b) * r[u + n] - first - second
        layers.append(block)
    return base, layers


# Strict positivity is necessary for every individual gap and for their sums.
# Test both alternatives of each simple rank and adjacent alternatives of
# the joint rank. Mixed left/right singleton sums tighten the suffix bound.
MIX = [(0, 1), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 2), (0, 3), (1, 2), (1, 3), (4, 5, 6, 7)]
COEF = np.zeros((8, 8 + len(MIX)), dtype=np.int64)
COEF[:, :8] = np.eye(8, dtype=np.int64)
for a, cols in enumerate(MIX, 8):
    COEF[list(cols), a] = 1


def branch(f, base, layers, orient, side):
    levels, edges = lattice(f.T)
    # Suffix upper bounds are computed for each scalar projection separately.
    # A106's restriction need not enter this relaxed upper bound.
    start = base @ COEF
    maxima = [None] * (f.T + 1)
    maxima[-1] = np.zeros((len(levels[-1]), len(start)), dtype=np.int64)
    offsets = [None] * f.T
    for t in reversed(range(f.T)):
        cost = f.C[t + 1] * S
        fee = []
        for a, b in LABELS:
            w = (a ^ orient[0]) * cost
            z = (b ^ orient[1]) * cost
            fee.append([w, w, z, z] + [w + z] * 4)
        offsets[t] = np.array(fee, dtype=np.int64)
        opt = None
        for h in range(4):
            move = (layers[t][h] - offsets[t][h]) @ COEF
            val = move + maxima[t + 1][edges[t][h]]
            opt = val if opt is None else np.maximum(opt, val)
        maxima[t] = opt
    nodes = merged = pruned = 0
    if np.any(start + maxima[0][0] <= 0):
        return None, [0, 0, 0]
    # Traverse viable paths. Each item carries the full 8-vector, and the actual
    # masks only for extraction of a counterexample. Exact-state coalescing.
    todo = [(0, np.zeros(1, dtype=np.int32), base.reshape(1, 8), np.zeros(1, dtype=np.int64))]
    while todo:
        t, src, scores, code = todo.pop()
        children = []
        for h, (a, b) in enumerate(LABELS):
            dst = edges[t][h, src]
            value = scores + layers[t][h, src] - offsets[t][h]
            keep = np.all(value @ COEF + maxima[t + 1][dst] > 0, axis=1)
            if side is not None and t == 2:
                keep &= (levels[3][dst, 0] >= 2) == side
            nodes += len(dst)
            pruned += len(dst) - int(keep.sum())
            if not keep.any():
                continue
            new = code[keep] | ((a | (b << f.T)) << t)
            if t == f.T - 1:
                need((value[keep][0] > 0).all(), "terminal check")
                q = int(new[0])
                return (q % (1 << f.T), q >> f.T), [nodes, pruned, merged]
            children.append(np.column_stack((dst[keep], value[keep], new)))
        if not children:
            continue
        batch = np.vstack(children)
        if len(batch) > 32:
            key = np.ascontiguousarray(batch[:, :9]).view("V72").reshape(-1)
            _, idx = np.unique(key, return_index=True)
            merged += len(batch) - len(idx)
            batch = batch[idx]
        for left in range(0, len(batch), 4096):
            z = batch[left : left + 4096]
            todo.append((t + 1, z[:, 0], z[:, 1:9], z[:, 9]))
    return None, [nodes, pruned, merged]


def pair_test(f, pair, side=None):
    need(len(pair) == 2 and (side is None or f.T >= 3), "pair dimensions")
    base, local = increments(f, pair)
    out = {"side": side, "branches": {}}
    for orient in product([0, 1], repeat=2):
        fail, counts = branch(f, base, local, orient, side)
        out["branches"]["".join(map(str, orient))] = counts
        if fail is not None:
            g = f.gaps(pair, *fail)
            need(
                min(g) > 0 and (side is None or (((fail[0] & 7).bit_count() >= 2) == side)),
                f.tag,
                g,
            )
            out.update(cover=False, masks=fail, gaps=g)
            return out
    out["cover"] = True
    return out


# Lower bounds and counterexample checks use a separate bounded circulation.
# Python arbitrary-size integers allow large denominators after interpolation.
def circulation(arcs):
    # Transform lower bounds to supplies; solve and also evaluate an explicit
    # cut in the ORIGINAL network upon failure.
    vertices = {q for u, v, l, h in arcs for q in (u, v)}
    ids = {u: i for i, u in enumerate(sorted(vertices))}
    N = len(vertices)
    src, snk = N, N + 1
    G = [[] for _ in range(N + 2)]
    bal = [0] * N

    def edge(u, v, w):
        forward = [v, w, len(G[v])]
        back = [u, 0, len(G[u])]
        G[u].append(forward)
        G[v].append(back)
        return forward

    residual = []
    for u, v, l, h in arcs:
        need(0 <= l <= h and type(l) == type(h) == int, "edge bounds", u, v, l, h)
        i, j = ids[u], ids[v]
        bal[i] -= l
        bal[j] += l
        residual.append(edge(i, j, h - l))
    for i, d in enumerate(bal):
        if d > 0:
            edge(src, i, d)
        if d < 0:
            edge(i, snk, -d)
    required = sum(max(0, d) for d in bal)
    sent = 0
    while sent < required:
        dist = [-1] * len(G)
        dist[src] = 0
        todo = deque([src])
        while todo:
            u = todo.popleft()
            for v, w, _ in G[u]:
                if w and dist[v] < 0:
                    dist[v] = dist[u] + 1
                    todo.append(v)
        if dist[snk] < 0:
            reach = {u for u in ids if dist[ids[u]] >= 0}
            incoming = sum(l for u, v, l, h in arcs if v in reach and u not in reach)
            outgoing = sum(h for u, v, l, h in arcs if u in reach and v not in reach)
            need(incoming - outgoing == required - sent > 0, "infeasibility cut")
            return dict(
                feasible=False,
                reachable=sorted(reach),
                lower_in=incoming,
                upper_out=outgoing,
                deficit=incoming - outgoing,
            )
        ptr = [0] * len(G)

        def push(u, budget):
            if u == snk:
                return budget
            while ptr[u] < len(G[u]):
                arc = G[u][ptr[u]]
                v, w, j = arc
                if w and dist[v] == dist[u] + 1:
                    amount = push(v, min(w, budget))
                    if amount:
                        arc[1] -= amount
                        G[v][j][1] += amount
                        return amount
                ptr[u] += 1
            return 0

        while sent < required:
            gain = push(src, required - sent)
            if not gain:
                break
            sent += gain
    # Verify bounds, all row totals and slot balances directly.
    net = {u: 0 for u in vertices}
    for (u, v, l, h), a in zip(arcs, residual, strict=True):
        val = h - a[1]
        need(l <= val <= h, "flow box")
        net[u] -= val
        net[v] += val
    need(not any(net.values()), "flow conservation")
    return dict(feasible=True, total=sent)


def physical(f, plan, scale=1):
    need(
        len(plan) == f.T + 1
        and plan[0] == scale * f.p
        and sum(plan) == scale * sum(b for v, b, t in f.ev),
        "reference sum",
        f.tag,
    )
    arcs = []
    for j, (v, b, t) in enumerate(f.ev):
        arcs.append(("O", f"e{j}", b * scale, b * scale))
        arcs.extend((f"e{j}", f"s{s}", 0, v * scale) for s in range(t + 1))
    arcs.extend((f"s{s}", "O", h, h) for s, h in enumerate(plan))
    result = circulation(arcs)
    need(result["feasible"], "reference not physical", f.tag, result)
    return result


def joint(f, first, second):
    # Slot t in plan 1 -> EV i in plan 1 -> same EV in plan 2 -> slot t' in plan 2.
    # The bridge carries exactly d_i - a_i. Both tails have identical total.
    Z = 50 * (sum(b for v, b, t in f.ev) - f.p)
    arcs = [("B", "A", Z, Z)]
    for s in range(1, f.T + 1):
        for u, w, q in [("A", f"p{s}", first[s]), (f"q{s}", "B", second[s])]:
            arcs.append((u, w, max(0, 50 * q - f.C[s]), min(50 * f.C[s], 50 * q + f.C[s])))
    for j, (v, b, t) in enumerate(f.ev):
        arcs.append((f"x{j}", f"y{j}", 50 * max(0, b - v), 50 * min(b, t * v)))
        for s in range(1, t + 1):
            arcs.append((f"p{s}", f"x{j}", 0, 50 * v))
            arcs.append((f"y{j}", f"q{s}", 0, 50 * v))
    return circulation(arcs)


def incompatible(f, P, Q):
    out = joint(f, P, Q)
    need(not out["feasible"], "shared action found", f.tag)
    return out


def plan_sum(x, J):
    return sum(v for i, v in enumerate(x[1:]) if (J >> i) & 1)


def chain_plan(f, *sets):
    # Construct a common first allocation for nested rank maxima by bracketing p0.
    full = (1 << f.T) - 1
    chain = [0, *sets, full]
    need(all(A & B == A for A, B in zip(chain, chain[1:])), "non-nested")

    def free(mask):
        return [min(v, max(0, b - v * (mask % (1 << t)).bit_count())) for v, b, t in f.ev]

    previous = free(0)
    for mask in chain[1:]:
        current = free(mask)
        if sum(current) <= f.p <= sum(previous):
            remain = f.p - sum(current)
            x = current.copy()
            for j, r in enumerate(current):
                delta = min(remain, previous[j] - r)
                x[j] += delta
                remain -= delta
            need(not remain, "balance")
            break
        previous = current
    else:
        raise ValueError("p0 outside bracket")
    order = sorted(
        range(1, f.T + 1), key=lambda s: next(i for i, Z in enumerate(chain) if Z >> (s - 1) & 1)
    )
    plan = [f.p] + [0] * f.T
    for a, (v, b, t) in zip(x, f.ev, strict=True):
        left = b - a
        for s in order:
            if s <= t:
                d = min(v, left)
                plan[s] += d
                left -= d
        need(not left, "chain row")
    need(all(plan_sum(plan, Z) == f.rank(Z) for Z in chain), "greedy failure")
    return plan


def failed_pair_plan(f, pair, masks):
    # Construct the exact rational point missed by both frozen actions.
    J, K = masks
    P = chain_plan(f, J & K, J, J | K)
    Q = chain_plan(f, J & K, K, J | K)
    scale = 50 * S
    a, b = f.threshold(pair[0], J), f.threshold(pair[1], K)
    shift = scale * (plan_sum(P, J) - plan_sum(Q, J))
    need(shift == scale * (plan_sum(Q, K) - plan_sum(P, K)) >= 0, "segment")
    if shift:
        lo = max(F(0), F(a - scale * plan_sum(Q, J), shift))
        hi = min(F(1), F(scale * plan_sum(Q, K) - b, shift))
        need(lo < hi, "strict segment")
        alpha = (lo + hi) / 2
    else:
        alpha = F(0)
    den = alpha.denominator
    ref = [alpha.numerator * p + (den - alpha.numerator) * q for p, q in zip(P, Q)]
    physical(f, ref, den)
    gaps = [scale * plan_sum(ref, J) - den * a, scale * plan_sum(ref, K) - den * b]
    need(min(gaps) > 0, "reference does not exclude pair", f.tag)
    return dict(
        plan_numerators=ref,
        denominator=den,
        violation_numerators=gaps,
        weight_on_J_first=str(alpha),
        exact_flow=True,
    )


def direct_lower(f, P, Q, Js, Ks):
    # Try all one-cut-per-plan pairs, without reading any dual solution.
    # Sum the rank deficits, add p0 - sum(a), then minimize per car on its
    # physical interval. This even works with non-maximizing input profiles.
    best = None
    for J, K in product(Js, Ks):
        width = 0
        for m in (J, K):
            w = sum(f.C[t] for t in range(1, f.T + 1) if (m >> (t - 1)) & 1)
            width += min(w, sum(f.C[1:]) - w)
        need(width > 0, "positive cut widths")
        val = plan_sum(P, J) + plan_sum(Q, K) + f.p
        for v, d, t in f.ev:
            l, h = max(0, d - t * v), min(v, d)
            a = (J % (1 << t)).bit_count() * v
            b = (K % (1 << t)).bit_count() * v
            knots = [l, h] + [x for x in (d - a, d - b) if l <= x <= h]
            val += min(-x - min(d - x, a) - min(d - x, b) for x in knots)
        item = (F(val, width), val, width, J, K)
        best = item if best is None else max(best, item)
    frac, num, den, J, K = best
    need(50 * num > den, "independent rational lower bound", best)
    return dict(
        masks=[J, K],
        numerator=num,
        denominator=den,
        reduced=str(frac),
        margin_50num_minus_den=50 * num - den,
    )


def triple(f):
    z = read(CERT / "three_plans.json")
    plans = z["plans"]
    need(len(plans) == 3 and len(z["nested"]) == 3, "triple inputs")
    feasible = [physical(f, p) for p in plans]
    for p, masks in zip(plans, z["nested"]):
        need(all(plan_sum(p, J) == f.rank(J) for J in masks), "not tight", masks)
        need(joint(f, p, p)["feasible"], "same-plan control")
    return dict(
        physical=feasible,
        diagonal_control=True,
        direct_bounds={
            f"{i}-{j}": direct_lower(f, plans[i], plans[j], z["nested"][i], z["nested"][j])
            for i, j in combinations(range(3), 2)
        },
        pairwise={
            f"{i}-{j}": incompatible(f, plans[i], plans[j]) for i, j in combinations(range(3), 2)
        },
    )


def two_lower(f):
    if len(f.frozen) == 2:
        ids = f.hints
        need(len(ids) == 2 and len(f.train) == 50, "training hints", f.tag, ids)
        P, Q = [f.train[i] for i in ids]
        evidence = dict(training_indices=ids)
    else:
        # Previously certified cut pairs from the zero-bit audit; construct
        # their maximizing profiles anew and test incompatibility directly.
        cuts = {"A112": (16777200, 31), "A117": (127, 16777200)}[f.tag]
        P, Q = [chain_plan(f, m) for m in cuts]
        evidence = dict(maximizing_masks=cuts, plans=[P, Q])
    evidence["physical"] = [physical(f, p) for p in (P, Q)]
    evidence["obstruction"] = incompatible(f, P, Q)
    return evidence


def small_checks():
    # Independent comparison of all four orientation choices and all clipping
    # decisions with direct unpruned evaluation on small exact examples.
    from random import Random

    rng = Random(20261212)
    count = Counter()
    for trial in range(32):
        f = object.__new__(Fleet)
        f.tag = "small"
        f.T = 3 + trial % 4
        f.ev = []
        for h in range(6):
            t = f.T if h == 0 else rng.randint(0, f.T)
            c = rng.choice([1, 3, 7, 15])
            d = rng.randint(0, (t + 1) * c)
            f.ev.append((c, d, t))
        f.C = [sum(v for v, b, t in f.ev if t >= s) for s in range(f.T + 1)]
        lo = [max(0, b - t * v) for v, b, t in f.ev]
        hi = [min(v, b) for v, b, t in f.ev]
        f.p = rng.randint(sum(lo), sum(hi))
        pair = []
        for _ in range(2):
            a = lo.copy()
            for j in rng.sample(range(6), 6):
                a[j] += min(hi[j] - a[j], f.p - sum(a))
            pair.append([v * S for v in a])
        limits = range(1 << f.T)
        rank = [f.rank(s) * 50 * S for s in limits]
        A, B = [[f.threshold(x, s) for s in limits] for x in pair]
        bad = set()
        for j, k in product(limits, repeat=2):
            if rank[j] > A[j] and rank[k] > B[k] and rank[j & k] + rank[j | k] > A[j] + B[k]:
                bad.add((j & 7).bit_count() >= 2)
        count["mask_pairs"] += 4**f.T
        for side in (None, False, True):
            answer = pair_test(f, pair, side)
            expect = not (bad if side is None else side in bad)
            need(answer["cover"] == expect, "brute mismatch", trial, side)
            count["covered" if expect else "failed"] += 1
    need(count["covered"] and count["failed"], "both controls needed")
    return dict(count)


def one_fleet(tag, receipt, claimed):
    f = Fleet(tag)
    n = len(f.frozen)
    m = len(f.menu)
    need(n in (1, 2) and m in (1, 2, 3), tag, "unexpected size")
    out = dict(T=f.T, frozen_size=n)
    if n == 2:
        test = pair_test(f, f.frozen)
        out["frozen_check"] = test
        old = test["cover"]
        if not old:
            test["counterexample"] = failed_pair_plan(f, f.frozen, test["masks"])
            J, K = (int(claimed["failed_cut_" + str(q)]) for q in (1, 2))
            g = f.gaps(f.frozen, J, K)
            need(min(g) > 0, tag, "archived failure")
            test["archived_failure"] = dict(masks=[J, K], gaps=g)
    else:
        old = m == 1 and f.menu == f.frozen
    if m == 1:
        # Reuse only previously checked singletons. Bind all data, frozen and
        # replacement actions, including ordering, to the exact prior instances.
        sig = hashlib.sha256(
            json.dumps([f.ev, f.p, f.frozen, f.menu[0]], separators=(",", ":")).encode("ascii")
        ).hexdigest()
        r = receipt["items"][tag]
        need(
            sig == r["sha256"]
            and n == 1
            and r["masks"] == 1 << f.T
            and r["signed_gap"] <= 0
            and old == r["original_pass"],
            "singleton receipt",
            tag,
        )
        out["prior_singleton"] = r
    else:
        out["one_entry_excluded"] = two_lower(f)
        if m == 2:
            # Deliberately do a fresh search even if the pair is unchanged.
            out["upper"] = pair_test(f, f.menu)
            need(out["upper"]["cover"], tag, "failed upper")
        else:
            need(tag == "A106", "unexpected triple")
            out["upper"] = []
            for h in (0, 1):
                result = pair_test(f, [f.menu[0], f.menu[1 + h]], bool(h))
                need(result["cover"], "failed side", h)
                out["upper"].append(result)
            out["two_entries_excluded"] = triple(f)
    bits = (m - 1).bit_length()
    need(
        (n, int(old), m, bits)
        == tuple(
            int(claimed[key])
            for key in ("training_min", "rounded_original_covers_all", "universal_min", "bits")
        ),
        tag,
        "cover.csv",
    )
    out.update(frozen_covers=old, minimum=m, bits=bits)
    return out


def main():
    source(Path(__file__).resolve())
    receipt = read(HOME / "singleton_receipts.json")
    table = records(CERT / "cover.csv")
    claimed = {r["fleet"]: r for r in table}
    expected = {g + str(i) for g in ("A", "B") for i in range(100, 120)}
    need(len(table) == 40 and set(claimed) == expected, "collection mismatch")
    checks = small_checks()
    fleets = {}
    for tag in sorted(expected):
        fleets[tag] = one_fleet(tag, receipt, claimed[tag])
        print(
            tag,
            "minimum",
            fleets[tag]["minimum"],
            "frozen",
            fleets[tag]["frozen_covers"],
            flush=True,
        )
    sizes = Counter(z["minimum"] for z in fleets.values())
    pairs = {tag: z for tag, z in fleets.items() if z["frozen_size"] == 2}
    failed = [tag for tag, z in pairs.items() if not z["frozen_covers"]]
    need(sizes == {1: 6, 2: 33, 3: 1} and len(pairs) == 32 and len(failed) == 9, "summary mismatch")
    summary = dict(
        minimum_sizes=dict(sorted(sizes.items())),
        frozen_pairs=len(pairs),
        frozen_pairs_covering=len(pairs) - len(failed),
        frozen_pairs_failing=failed,
        frozen_covering_all_sizes=sum(z["frozen_covers"] for z in fleets.values()),
        conditional_checks=2,
        prior_singleton_receipts=sizes[1],
        independently_excluded_singletons=sum(z["minimum"] >= 2 for z in fleets.values()),
    )
    output = dict(
        status="verified",
        summary=summary,
        unpruned_controls=checks,
        units=dict(
            plan_ticks=10000,
            allocation_ticks=10**10,
            joint_flow_ticks=500000,
            gaps="50 times the rank deficit after band, in allocation ticks",
            branches="[visited children, pruned children, merged children]",
            indices="slot 1 is mask bit 0; plan indices are zero-based",
        ),
        prior_singleton_audit_sha256=receipt["prior_sha256"],
        fleets=fleets,
        sha256_relative_to_replication=dict(sorted(HASH.items())),
    )
    (HOME / "results.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(summary)


if __name__ == "__main__":
    main()
