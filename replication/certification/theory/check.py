"""Independent, offline, exact checks of the nested charging construction. Python 3.11+."""

from collections import defaultdict, deque
from fractions import Fraction as F
from functools import lru_cache
from itertools import product, combinations
from math import ceil, comb, factorial, lcm
from pathlib import Path
from random import Random
import json, hashlib, sys

HERE = Path(__file__).resolve().parent
SEED = 4122026
if not __debug__:
    raise RuntimeError("Use Python without -O. Assertions are the checks.")


def before(u, v):
    return u[:2] != v[:2] and u[0] >= v[0] and u[1] <= v[1]


def order_checks():
    # A bit in position J indicates that the selected prefix hits the duration.
    K = 7
    grid = list(product(range(1, K + 1), repeat=2))
    hit = {}
    for m, h in grid:
        prefix = (1 << (m + h - 1)) - 1
        hit[m, h] = sum(1 << j for j in range(1 << (2 * K - 1)) if (j & prefix).bit_count() >= m)
    for u, v in product(grid, repeat=2):
        assert (hit[u] & ~hit[v] == 0) == (u == v or before(u, v)), (u, v)
    # For each pattern of holes count the possible upward-closed full sets.
    grid = list(product(range(1, 4), repeat=2))
    ideals = set()
    counts = []
    for occupied in range(1 << 9):
        upper = {
            i: sum(1 << j for j in range(9) if before(grid[j], grid[i]))
            for i in range(9)
            if occupied >> i & 1
        }
        f = occupied
        images = set()
        while True:
            closure = f
            for i in upper:
                if f >> i & 1:
                    closure |= upper[i]
            if closure & occupied == f:
                assert closure not in images
                images.add(closure)
                ideals.add(closure)
            if not f:
                break
            f = (f - 1) & occupied
        counts.append(len(images))
    assert len(ideals) == max(counts) == comb(6, 3)
    return dict(
        K=K,
        ordered_pairs=K**4,
        subsets_per_pair=2 ** (2 * K - 1),
        occupied_patterns_K3=len(counts),
        closed_sets_including_holes_K3=sum(counts),
        max_closed_sets_K3=max(counts),
    )


@lru_cache(None)
def schedules(m, h, v):
    # Base 64 packs all slot sums into one integer. No carry when total rate < 64.
    options = defaultdict(set)
    for xs in product(range(v + 1), repeat=m + h):
        if sum(xs) == m * v:
            options[xs[0]].add(sum(x << (6 * t) for t, x in enumerate(xs)))
    return options


def s_curves(cells):
    assert sum(c[2] for c in cells) < 64
    cells = sorted(cells, key=lambda c: (c[0] - c[1], c[0]), reverse=True)
    # Project all schedules directly onto aggregate curves, without rank cuts.
    all_curves = {0}
    for c in sorted(cells, key=lambda c: sum(c[:2]), reverse=True):
        opts = set().union(*schedules(*c).values())
        all_curves = {x + y for x in all_curves for y in opts}
    # Second calculation enforces priority and <=1 partial from the outset.
    states = {(0, 0): {0}}
    for j, c in enumerate(cells):
        deps = sum(1 << i for i in range(j) if before(cells[i], c))
        nxt = defaultdict(set)
        for (full, p), curves in states.items():
            for a, opts in schedules(*c).items():
                partial = 0 < a < c[2]
                if (a and full & deps != deps) or (partial and p):
                    continue
                key = (full | ((a == c[2]) << j), p + partial)
                nxt[key].update(x + y for x in curves for y in opts)
        states = nxt
    restricted = set().union(*states.values())
    assert restricted == all_curves, (cells, next(iter(all_curves - restricted), None))
    binary = set().union(*(s for (_, p), s in states.items() if not p))
    return dict(
        cells=cells,
        distinct_curves=len(all_curves),
        priority_one_partial=len(restricted),
        not_covered_with_endpoints_only=len(all_curves - binary),
    )


def s_checks():
    grid = list(product(range(1, 4), repeat=2))
    examples = [
        [(*g, 2) for g in grid],
        [(*g, v) for g, v in zip(grid, (3, 2, 1, 1, 2, 1, 2, 1, 2))],
        [(1, 1, 3), (2, 2, 2), (3, 3, 3), (3, 1, 1), (2, 3, 1)],
    ]
    return [s_curves(e) for e in examples]


def protected(rates, amount):
    # Indexed by descending deadline. Both protected quantities fill in this order.
    out = []
    for v in rates:
        x = min(v, amount)
        out.append(x)
        amount -= x
    assert not amount
    return out


def lh_checks():
    totals = defaultdict(int)
    worst = defaultdict(int)
    examples = {}
    for K in [2, 3, 5, 10, 50]:
        for i in range(1, K + 1):
            for rates in [(1, 2, 4), (5, 1, 2), (2, 3, 1, 5), (1, 11), (11, 1), (7,)]:
                V = sum(rates)
                for old in range(V + 1):
                    edge = F(2 * K * old, 2 * K + i)
                    for new in set(range(ceil(edge), V + 1)) | {edge}:
                        if old == new:
                            continue
                        a, b = protected(rates, old), protected(rates, new)
                        drop = old > new
                        if drop:
                            assert 2 * K * (old - new) <= i * new
                            totals["decrease"] += 1
                            totals["equality"] += int(2 * K * (old - new) == i * new)
                            totals["boundary_overlap"] += int(any(0 < y < x for x, y in zip(a, b)))
                        else:
                            totals["increase"] += 1
                        # L charge and H headroom both equal (i-1)v + old protected.
                        # For the easy direction use the minimum long duration K+1.
                        # For each row the maximum in a particular slot is min(v, mass).
                        err = F(0)
                        for j, (v, x, y) in enumerate(zip(rates, a, b)):
                            mass = (i - 1) * v + x if drop else (K + 1) * v - x
                            if x != y:
                                assert mass >= abs(x - y) > 0
                                err += F(abs(x - y) * min(v, mass), mass)
                            if drop and err:
                                assert sum(rates[: j + 1]) >= new
                                assert err <= F(2 * (old - new), i)
                            ratio = K * err / sum(rates[: j + 1])
                            tag = ("drop_i1" if i == 1 else "drop_i_ge2") if drop else "increase"
                            if ratio > worst[tag]:
                                worst[tag] = ratio
                                examples[tag] = (K, i, rates, old, str(new), j + 1)
                            assert ratio <= 1, (K, i, rates, old, new, j, ratio)
                            totals["active_prefix_checks"] += 1
    # A stress family for the proportional correction: i=2, K=r^2,
    # descending-deadline rates (K,r), protected drops from K+1 to K.
    stress = {}
    for r in (3, 10, 100, 1000):
        K = r * r
        a, b = protected((K, r), K + 1), protected((K, r), K)
        assert a == [K, 1] and b == [K, 0]
        err = F(r, r + 1)
        fraction = K * err / (K + r)
        assert fraction == F(r * r, (r + 1) ** 2) < 1
        stress[K] = str(fraction)
    return dict(
        totals,
        worst_band_fraction={k: str(v) for k, v in worst.items()},
        examples=examples,
        stress_i2_fraction=stress,
    )


def budget(K, V, rho, Q, counters):
    assert sum(rho) <= Q <= sum(V)
    b = [F(2 * K * x, 2 * K + i) for i, x in enumerate(rho, 1)]
    D = Q - sum(b)
    assert (D > 0) == (Q > 0)
    key = [ceil(K * x / D) if Q else 0 for x in b]
    den = sum(key)
    cost = sum(i * z for i, z in enumerate(key, 1))
    assert cost <= 3 * K * K
    assert not Q or den * D <= K * Q
    assert cost <= 2 * K * K + K * (K + 1) // 2
    # This part only consumes the public data and the enumerated vector.
    raw = [F(Q * z, den) if den else F(0) for z in key]
    y = list(map(min, raw, V))
    counters["total"] += 1
    counters["zero_Q"] += int(not Q)
    counters["positive_Q_zero_key"] += int(bool(Q) and not den)
    counters["cap_binds"] += int(y != raw)
    counters["greedy_top_up"] += int(sum(y) < Q)
    for j, v in enumerate(V):
        y[j] += min(v - y[j], Q - sum(y))
    assert sum(y) == Q and all(z >= x for z, x in zip(raw, b))
    for i, (w, x, r, v) in enumerate(zip(y, b, rho, V), 1):
        assert x <= w <= v and 2 * K * (r - w) <= i * w
    return y


def count_keys(K, limit):
    dp = [1] + [0] * limit
    for i in range(1, K + 1):
        for t in range(i, limit + 1):
            dp[t] += dp[t - i]
    return sum(dp)


def weight_checks():
    summary = defaultdict(int)
    for K in [2, 3, 4]:
        # Integral rho, caps and Q, including holes and unspent reference budget.
        for V in product(range(4), repeat=K):
            for rho in product(*(range(v + 1) for v in V)):
                for Q in range(sum(rho), sum(V) + 1):
                    budget(K, V, rho, Q, summary)
    summary["integer_cases"] = summary["total"]
    rng = Random(SEED)
    for K in [2, 3, 5, 10, 50, 100]:
        for _ in range(40):
            V = [F(rng.choice([0, 1, 5, 2**30, F(1, 2**30)])) for i in range(K)]
            rho = [v * rng.randrange(9) / 8 for v in V]
            Q = sum(rho) + (sum(V) - sum(rho)) * rng.randrange(9) / 8
            budget(K, V, rho, Q, summary)
    table = []
    for K in [2, 3, 4, 5, 10, 20, 25, 50, 100]:
        N = count_keys(K, 3 * K * K)
        assert N * factorial(K) ** 2 <= (4 * K * K) ** K
        if K <= 4:

            def brute(i, left):
                if i == 1:
                    return left + 1
                return sum(brute(i - 1, left - i * x) for x in range(left // i + 1))

            assert N == brute(K, 3 * K * K)
        U = N * (1 + K**3) * comb(2 * K, K)
        table.append(dict(K=K, keys=N, upper_menu=U, bits=(U - 1).bit_length()))
    return dict(summary, finite_counts=table)


# Feasibility oracle for bounded circulations, fully integer after clearing
# denominators. Feasible solutions are checked again for node balance.
def circulation(arcs):
    scale = lcm(*(b.denominator for arc in arcs for b in arc[2:]))
    S, T = object(), object()
    G = defaultdict(list)
    balance = defaultdict(int)

    def add(u, v, cap):
        f = [v, cap, None]
        r = [u, 0, f]
        f[2] = r
        G[u].append(f)
        G[v].append(r)
        return f

    original = []
    for u, v, lo, hi in arcs:
        assert 0 <= lo <= hi
        l, r = int(lo * scale), int(hi * scale)
        balance[u] -= l
        balance[v] += l
        original.append((u, v, l, r, add(u, v, r - l)))
    for u, b in balance.items():
        if b > 0:
            add(S, u, b)
        if b < 0:
            add(u, T, -b)
    # Edmonds-Karp. Zero residual on every super-source edge certifies feasibility.
    while True:
        queue = deque([S])
        pred = {S: None}
        while queue and T not in pred:
            u = queue.popleft()
            for edge in G[u]:
                v, cap, _ = edge
                if cap and v not in pred:
                    pred[v] = u, edge
                    queue.append(v)
        if T not in pred:
            break
        v = T
        path = []
        while v != S:
            v, edge = pred[v]
            path.append(edge)
        dx = min(e[1] for e in path)
        for e in path:
            e[1] -= dx
            e[2][1] += dx
    if any(e[1] for e in G[S]):
        return None
    result = {}
    check = defaultdict(int)
    for u, v, l, r, e in original:
        y = r - e[1]
        assert l <= y <= r
        result[u, v] = F(y, scale)
        check[u] -= y
        check[v] += y
    assert not any(check.values())
    return result


def tail(rows, first, curve, eps):
    # Rows are (deadline, rating, demand), with common start 0.
    assert sum(first) == curve[0] and sum(curve) == sum(d for T, v, d in rows)
    arcs = []
    for j, (T, v, d) in enumerate(rows):
        z = d - first[j]
        assert 0 <= first[j] <= v and 0 <= z <= T * v
        arcs.append(("A", j, z, z))
        for t in range(1, T + 1):
            arcs.append((j, -t, 0, v))
    for t in range(1, len(curve)):
        C = sum(v for T, v, d in rows if T >= t)
        l, r = max(0, curve[t] - eps * C), min(C, curve[t] + eps * C)
        arcs.append((-t, "Z", l, r))
    arcs.append(("Z", "A", sum(curve[1:]), sum(curve[1:])))
    flow = circulation(arcs)
    assert flow is not None, (rows, first, curve, eps)
    return [
        [first[j]] + [flow.get((j, -t), 0) for t in range(1, len(curve))] for j in range(len(rows))
    ]


def fill(total, caps):
    res = []
    for v in caps:
        x = min(v, total)
        res.append(x)
        total -= x
    assert total == 0
    return res


def compress(cells, x, curve, counters):
    # Construct the ordered first powers without any LP objective.
    for u in cells:
        for v in cells:
            if before(u, v):
                shift = min(u[2] - x[u], x[v])
                counters["comparable_transfers"] += int(shift > 0)
                x[u] += shift
                x[v] -= shift

    def valid():
        return all(not before(u, v) or x[u] == u[2] or x[v] == 0 for u in cells for v in cells)

    assert valid()
    rows = [(m + h - 1, r, m * r) for m, h, r in cells]
    sched = dict(zip(cells, tail(rows, [x[c] for c in cells], curve, 0)))
    partial = [c for c in cells if 0 < x[c] < c[2]]
    while len(partial) > 1:
        a, b = sorted((partial.pop(), partial.pop()), key=lambda c: sum(c[:2]))
        T = sum(a[:2]) - 1
        pair = [p + q for p, q in zip(sched[a], sched[b])]
        lo = [max(0, s - b[2]) for s in pair[: T + 1]]
        hi = [min(s, a[2]) for s in pair[: T + 1]]
        target = a[0] * a[2]
        endpoints = [t for t in (lo[0], hi[0]) if sum(lo[1:]) <= target - t <= sum(hi[1:])]
        assert endpoints
        x[a] = endpoints[0]
        x[b] = pair[0] - x[a]
        y = fill(target - x[a] - sum(lo[1:]), [h - l for h, l in zip(hi[1:], lo[1:])])
        sched[a] = [x[a]] + [l + z for l, z in zip(lo[1:], y)] + [0] * (len(pair) - 1 - T)
        sched[b] = [p - u for p, u in zip(pair, sched[a])]
        for c in (a, b):
            assert sum(sched[c]) == c[0] * c[2]
            if 0 < x[c] < c[2]:
                partial.append(c)
        counters["partial_pair_eliminations"] += 1
        assert valid()
    assert sum(0 < x[c] < c[2] for c in cells) <= 1
    tail(rows, [x[c] for c in cells], curve, 0)


def classify(m, h, K):
    if not m or not h:
        return "fixed"
    if m <= K:
        return "S" if h <= K else "L"
    return "H" if h <= K else "M"


def mixed(K, trial, rng, counters, stats):
    # Start with physical EVs having integral or fractional full-rate durations.
    # h here is the slack of the floor-duration piece.
    evs = []

    def vehicle(m, h, rate=None, residue=None):
        c = rate or rng.choice((2, 3, 5, 13, 61))
        r = rng.randrange(c) if residue is None and h else (residue or 0)
        evs.append((m + h - 1, c, m * c + r))

    for _ in range(rng.randint(2, 11)):
        vehicle(rng.randint(1, K), rng.randint(1, K))
    if trial % 5:
        for _ in range(2):
            vehicle(rng.randint(K + 1, K + 3), rng.randint(K + 1, K + 3))
    for _ in range(rng.randint(1, 4)):
        i = rng.randint(1, K)
        j = rng.randint(K + 1, K + 5)
        if trial % 7 != 0:
            vehicle(i, j)
        if trial % 7 != 1:
            vehicle(j, i)
    if trial % 3 == 0:
        vehicle(0, 1)
        vehicle(2, 0)
    width = max(e[0] for e in evs) + 1
    classes = defaultdict(list)
    curve = [0] * width
    paths = {}
    for j, (T, c, d) in enumerate(evs):
        m, r = divmod(d, c)
        counters["split_evs"] += int(r > 0)
        for a, v in ((m, c - r), (m + 1, r)):
            if not v:
                continue
            h = T + 1 - a
            # Integer-valued schedule, with random partial powers.
            w = [0] * width
            for _ in range(v):
                for t in rng.sample(range(T + 1), a):
                    w[t] += 1
                    curve[t] += 1
            key = (a, h, v, j)
            paths[key] = w
            classes[classify(a, h, K)].append(key)
    counters["all_four_free_classes"] += int(all(classes[t] for t in "SMLH"))
    first = [F(0)] * len(evs)
    for u in classes["fixed"]:
        first[u[3]] += paths[u][0]
    P = curve[0] - sum(first)
    groups = defaultdict(list)
    for u in classes["S"]:
        groups[u[:2]].append(u)
    cells = sorted(
        [(m, h, sum(t[2] for t in g)) for (m, h), g in groups.items()], key=lambda c: (-c[0], c[1])
    )
    old = {c: sum(paths[t][0] for t in groups[c[:2]]) for c in cells}
    scurve = [sum(paths[t][j] for t in classes["S"]) for j in range(width)]
    compress(cells, old, scurve, counters)
    lo, hi = {}, {}
    for c in cells:
        v = c[2]
        if 0 < old[c] < v:
            q = K * old[c] // v
            lo[c], hi[c] = F(q * v, K), F((q + 1) * v, K)
            counters["partial_box"] += 1
        else:
            lo[c] = hi[c] = old[c]
    V = {g: sum(t[2] for t in classes[g]) for g in "MLH"}
    y0 = sum(paths[t][0] for g in "LH" for t in classes[g])
    low = max(0, P - sum(hi.values()) - V["M"])
    high = min(V["L"] + V["H"], P - sum(lo.values()))
    assert low <= y0 <= high
    y = max(low, min(V["H"], high))
    if y <= V["H"]:
        side = "H"
        Q = y
    else:
        side = "L"
        Q = V["H"] + V["L"] - y
    counters["budget_" + side] += 1
    counters["hit_class_boundary"] += int(y == V["H"])
    extra = fill(P - y - sum(lo.values()), [hi[c] - lo[c] for c in cells] + [V["M"]])
    for c, incr in zip(cells, extra):
        for t in groups[c[:2]]:
            first[t[3]] += F((lo[c] + incr) * t[2], c[2])
    for t in classes["M"]:
        first[t[3]] += F(extra[-1] * t[2], V["M"])
    for g in "LH":
        families = [
            sorted(
                (t for t in classes[g] if t[int(g == "H")] == i),
                key=lambda t: (sum(t[:2]), t[3]),
                reverse=g == "H",
            )
            for i in range(1, K + 1)
        ]
        cap = [sum(t[2] for t in fam) for fam in families]
        current = [sum(paths[t][0] for t in fam) for fam in families]
        rho = [v - x if g == "L" else x for v, x in zip(cap, current)]
        dest = budget(K, cap, rho, Q, stats) if g == side else cap
        counters["protected_decreases"] += sum(b < a for a, b in zip(rho, dest))
        for fam, v, amt, x in zip(families, cap, dest, current):
            if not fam:
                continue
            r = [t[2] for t in fam]
            # Independently test that reordering preserves the exact family curve.
            rows = [(m + h - 1, u, m * u) for m, h, u, j in fam]
            p = [sum(paths[t][j] for t in fam) for j in range(width)]
            tail(rows, fill(x, r), p, 0)
            counters["exact_priority_group_flows"] += 1
            for t, w in zip(fam, fill(v - amt if g == "L" else amt, r)):
                first[t[3]] += w
    # Recombine, then solve the banded problem at the original physical EV level.
    sched = tail(evs, first, curve, F(1, K))
    for (T, v, d), w in zip(evs, sched):
        assert sum(w) == d and all(0 <= x <= v for x in w) and not any(w[T + 1 :])
    for j in range(width):
        C = sum(v for T, v, d in evs if T >= j)
        assert K * abs(sum(w[j] for w in sched) - curve[j]) <= (C if j else 0)
    counters["banded_fleet_flows"] += 1


def integration():
    counters = defaultdict(int)
    stats = defaultdict(int)
    rng = Random(SEED)
    for K in (2, 3, 5, 8):
        for trial in range(100):
            mixed(K, trial, rng, counters, stats)
    return dict(counters, budget_diagnostics=dict(stats), K_values=[2, 3, 5, 8], trials_per_K=100)


def shared(Ts, demands, pa, pb, eps):
    # Slot nodes of the first plan feed per-EV bridges z_i = d_i-a_i.
    # The second plan's slots absorb the same z_i. Unit ratings, common time zero.
    assert pa[0] == pb[0] and sum(pa) == sum(pb) == sum(demands)
    arcs = []
    for j, (T, d) in enumerate(zip(Ts, demands)):
        a, b = ("in", j), ("out", j)
        arcs.append((a, b, max(0, d - 1), min(T, d)))
        for t in range(1, T + 1):
            arcs.extend([(t, a, 0, 1), (b, -t, 0, 1)])
    for t in range(1, len(pa)):
        C = sum(T >= t for T in Ts)
        for u, v, p in [("A", t, pa[t]), (-t, "B", pb[t])]:
            arcs.append((u, v, max(0, p - eps * C), min(C, p + eps * C)))
    total = sum(demands) - pa[0]
    arcs.append(("B", "A", total, total))
    return circulation(arcs) is not None


def lower():
    for eps in (F(0), F(1, 5), F(24999, 100000), F(1, 4), F(3, 10)):
        assert shared([1, 3], [1, 2], [1, 0, 1, 1], [1, 2, 0, 0], eps) == (eps >= F(1, 4))
    out = []
    for k, eps in [(4, F(1, 8)), (6, F(1, 50)), (8, F(1, 50)), (8, F(1, 16))]:
        Ts = list(range(2, 2 * k + 1, 2))
        demands = list(range(1, k + 1))
        cases = {}
        for ones in combinations(range(k), k // 2):
            plan = [k // 2]
            for j in range(k):
                count = 1 + int(j - 1 in ones) - int(j in ones)
                plan += [k - j] * count + [0] * (2 - count)
                assert sum(t > 0 for t in plan[1:]) == j + 1 - int(j in ones)
            assert shared(Ts, demands, plan, plan, F(0))
            cases[frozenset(ones)] = plan
        separated = control = total = 0
        for s, t in combinations(cases, 2):
            total += 1
            yes = shared(Ts, demands, cases[s], cases[t], eps)
            if len(s ^ t) > 2 * eps * k * (k + 1):
                separated += 1
                assert not yes
            control += int(yes)
        out.append(
            dict(
                k=k,
                eps=str(eps),
                plans=len(cases),
                pairs=total,
                guaranteed_disjoint=separated,
                observed_disjoint=total - control,
                observed_overlap=control,
            )
        )
    # A positive control at a relaxed tolerance is useful for detecting vacuous feasibility tests.
    assert any(x["observed_overlap"] for x in out)
    return dict(two_EV_threshold="1/4", staircase=out)


def main():
    hashes = {Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    functions = [order_checks, s_checks, lh_checks, weight_checks, integration, lower]
    results = dict(seed=SEED, python=sys.version.split()[0], sha256=hashes)
    for fn in functions:
        results[fn.__name__] = fn()
        print(fn.__name__, "passed", flush=True)
    results["status"] = "passed"
    (HERE / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
