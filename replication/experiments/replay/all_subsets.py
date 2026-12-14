"""Independently enumerate each of the 2**27 subsets for each September 9 entry.

Run on the processed workday inputs. The two entries come from the published
fit. The test below uses the direct ranks, no dominance or suffix pruning.
The slot order and the selected prefix count allow batching all subsets.
"""

import argparse
from functools import lru_cache
from pathlib import Path

from opening import NOMINAL, Fit, Opening, case, np, plan_set


def verify(source):
    c, d, shape, factor = case(source, 3, NOMINAL)
    base = next(plan_set(c, d, shape))[1]
    a = Opening(c, d, base[0], 3.328 * factor)
    assert a.t == 27 and abs(base[0] * 2 - 157.31) < 0.005
    pairs = [Fit(a).run(s) for s in ("late", "early")]
    assert all(sum(x) == a.p for x in pairs)
    # Work in exact storage units. Later arrivals affect W only. Each EV
    # present at opening contributes at its departure, including partial slots.
    # Compute both ranks directly. Contributions for each half depend only
    # on its mask and the number of earlier selected slots.
    mid = 14

    def block(start, end, prior):
        m = np.arange(1 << (end - start), dtype=np.int64)
        k = np.full(len(m), prior, dtype=np.int64)
        w = np.full(len(m), 0, dtype=object)
        xy = [[np.full(len(m), 0, dtype=object) for _ in range(2)] for _ in pairs]
        for s in range(start, end):
            b = (m >> (s - start)) & 1
            w += b.astype(object) * a.online[s]
            for i, dep in enumerate(a.end):
                if dep != s + 1:
                    continue
                cap = a.c[i]
                assert len(set(cap[1:dep])) <= 1
                for ix, entry in enumerate(pairs):
                    v = entry[i]
                    vals = []
                    for l in range(s + 1):
                        for take in (0, 1):
                            r = sum(cap[1 : 1 + l]) + cap[dep] * take
                            post = min(a.d[i] - v, r)
                            vals.append(
                                (
                                    50 * (min(a.d[i], r) - post),
                                    50 * (min(a.d[i], r + cap[0]) - post - v),
                                )
                            )
                    score = np.asarray(vals, dtype=object)[2 * k + b]
                    for e in (0, 1):
                        xy[ix][e] += score[:, e]
            k += b
        wc = sum(a.online[start:end]) - w
        return k, [[f - g for g in (w, wc) for f in (u, v)] for u, v in xy]

    # All comparisons are on mathematical integers. Store two signed integers
    # as (quotient,remainder) for fast lexicographic comparison in NumPy.
    base2 = 1 << 39

    def split_int(arr):
        assert all(type(z) is int and abs(z) < (1 << 62) * base2 for z in arr)
        return np.asarray(arr // base2, dtype=np.int64), np.asarray(
            arr % base2, dtype=np.int64
        )

    def positive(p, q):
        a, b = p
        c, d = q
        return (a[:, None] > c) | ((a[:, None] == c) & (b[:, None] > d))

    counts, left = block(0, mid, 0)
    seen = 0
    masks = [set(), set()]
    for k in range(mid + 1):
        indices = np.flatnonzero(counts == k)
        _, right = block(mid, a.t, k)
        hi = [[split_int(-z) for z in y] for y in right]
        for i in range(0, len(indices), 64):
            idx = indices[i : i + 64]
            seen += len(idx) * len(right[0][0])
            for pi in (0, 1):
                v = [positive(split_int(t[idx]), r) for t, r in zip(left[pi], hi[pi])]
                u, w = np.nonzero((v[0] & v[1]) | (v[2] & v[3]))
                masks[pi].update(int(t) for t in (idx[u] + (w << mid)))
    assert seen == 2**27 and list(map(len, masks)) == [128, 2414], (
        seen,
        list(map(len, masks)),
    )
    raw = []
    for x, group in zip(pairs, masks):
        original = a.all_failures(x)
        assert group == set(original)
        # Verify each numerical gap again without separating the time set.
        g = {}
        for mask in group:
            W = sum(v for j, v in enumerate(a.online) if mask >> j & 1)
            h = h0 = post = 0
            for j, cap in enumerate(a.c):
                slots = sum(v for k, v in enumerate(cap[1:]) if mask >> k & 1)
                h += min(a.d[j], slots)
                h0 += min(a.d[j], slots + cap[0])
                post += min(a.d[j] - x[j], slots)
            g[mask] = 50 * (min(h, h0 - a.p) - post) - min(W, sum(a.online) - W)
        assert original == g and min(g.values()) > 0
        raw.append(g)
    rank = lru_cache(None)(a.rank)
    gap = max(
        l + r + 50 * (rank(j & k) + rank(j | k) - rank(j) - rank(k))
        for j, l in raw[0].items()
        for k, r in raw[1].items()
    )
    assert gap < 0
    assert len(masks[0]) * len(masks[1]) == 308992
    print(
        f"Checked {seen:,} subsets per entry, including all 128 and 2,414 failed cuts."
    )
    print(f"Maximum joint gap over 308,992 pairs: {gap / (50 * a.scale):.8f} kWh.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Processed workday inputs"
    )
    verify(parser.parse_args().source)
