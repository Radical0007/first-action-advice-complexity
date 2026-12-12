"""Check coverage of two first allocations over all continuous feasible futures.
The joint cut test rules out every simultaneous violation of two time-set cuts.
Slot 1 is bit 0. Units for demands and actions are 1e-4 and 1e-10 respectively.
"""

from functools import lru_cache
import numpy as np
from universal import data, S, U


def rank(c, d, e, p, q):
    k = np.array([(q & ((1 << int(t)) - 1)).bit_count() for t in e])
    a = int(np.minimum(k * c, d).sum())
    b = int(np.minimum((k + 1) * c, d).sum()) - p
    return min(a, b)


def th(c, d, e, p, x, q):
    k = np.array([(q & ((1 << int(t)) - 1)).bit_count() for t in e])
    return int(50 * np.minimum(k * c * S, d * S - x).sum() + min(int(k @ c), int((e - k) @ c)) * S)


def instance(tag):
    with np.load(data / (tag + ".npz")) as z:
        c, d = [np.rint(z[x] * U).astype(np.int64) for x in ("c", "d")]
        e = z["ends"]
        p = int(z["train"][0, 0])
    with np.load(data / "certificates" / (tag + ".npz")) as z:
        pair = z["frozen"]
    return c, d, e, p, pair


@lru_cache(None)
def state_setup(T):
    """Enumerate the three counts and four possible extensions of every prefix."""
    seq = []
    prev = None
    for t in range(T + 1):
        pre = np.array(
            [
                (a, b, l)
                for a in range(t + 1)
                for b in range(t + 1 - a)
                for l in range(t + 1 - a - b)
            ],
            np.int32,
        )
        k, j, h = pre.T
        trans = None
        if prev is not None:
            inv = np.zeros((t + 1,) * 3, dtype=np.int32)
            inv[tuple(pre.T)] = np.arange(len(pre))
            trans = np.stack(
                [
                    inv[tuple((prev + inc).T)]
                    for inc in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1])
                ],
                axis=1,
            )
        prev = pre
        seq.append((k + h, j + h, h, k + j + h, trans))
    return seq


def prep(c, d, e, p, pair):
    T = int(e.max())
    state = state_setup(T)
    x, y = pair
    assert x.sum() == y.sum() == S * p
    res = []
    for t in range(T + 1):
        j, k, i, u, trans = state[t]
        idx = e == t
        v = c[idx] * S
        z = d[idx] * S
        m = np.arange(t + 1)[:, None]
        a = 50 * np.minimum(m * v, z).sum(axis=1)
        b = 50 * (np.minimum((m + 1) * v, z).sum(axis=1) - x[idx].sum())
        fj = 50 * np.minimum(m * v, z - x[idx]).sum(axis=1)
        fk = 50 * np.minimum(m * v, z - y[idx]).sum(axis=1)
        P = np.stack(
            [a[j], b[j], a[k], b[k], a[i] + a[u], a[i] + b[u], b[i] + a[u], b[i] + b[u]], axis=1
        )
        res.append((P, fj[j], fk[k], v.sum()))
    return res, state


def test(c, d, e, p, pair, rule=None):
    """Search for simultaneous strict violations of the two actions. See Proposition 2."""
    assert len(pair) == 2 and int(e.max()) <= 24 and int(e.min()) >= 1
    assert np.all(pair >= S * np.maximum(0, d - e * c)) and np.all(pair <= S * np.minimum(c, d))
    assert np.all(pair.sum(axis=1) == S * p)
    assert sum(int(rate) * (int(t) + 1) for rate, t in zip(c, e)) * S * 200 < 10**17
    assert pair.dtype == np.int64 and (rule is None or 1 <= rule[0] <= int(e.max()))
    res, state = prep(c, d, e, p, pair)
    T = int(e.max())
    counts = []
    for g1, g2 in [(0, 1), (1, 0), (0, 0), (1, 1)]:
        delta = []
        for t, ((j, k, i, u, tr), (pp, fj, fk, v)) in enumerate(zip(state, res)):
            sj = fj + (t - j if g1 else j).astype(np.int64) * v
            sk = fk + (t - k if g2 else k).astype(np.int64) * v
            delta.append(
                pp - np.stack([sj, sj, sk, sk, sj + sk, sj + sk, sj + sk, sj + sk], axis=1)
            )
        if rule is not None:
            t, mx, side = rule
            good = state[t][0] <= mx
            if side:
                good = ~good
            # For special-side decisions the upper bound excludes prefixes outside that side.
            delta[t][~good, :] = (
                -(10**17)
            )  # larger in magnitude than the entire sum of the other increments
        # Each column of L is a valid nonnegative combination of the eight necessary strict inequalities.
        L = np.eye(8, dtype=np.int64)
        for ix in [
            [0, 1],
            [2, 3],
            [4, 5],
            [5, 7],
            [4, 6],
            [6, 7],
            [4, 5, 6, 7],
            [0, 3],
            [1, 2],
            [0, 2],
            [1, 3],
        ]:
            vec = np.zeros(8, dtype=np.int64)
            vec[ix] = 1
            L = np.column_stack((L, vec))
        hi = [None] * (T + 1)
        hi[T] = np.zeros((len(delta[T]), L.shape[1]), np.int64)
        for t in range(T, 0, -1):
            hi[t - 1] = (hi[t] + delta[t] @ L)[state[t][-1]].max(axis=1)
        # List all reachable prefixes. Collapse duplicate state/gap tuples.
        # Chunks bound transient storage and allow early exit on a witness.
        stack = [(0, np.zeros(1, np.int32), np.zeros((1, 8), np.int64), np.zeros((1, 2), np.int64))]
        alive = 0
        while stack:
            h, ix, scores, q = stack.pop()
            t = h + 1
            ix = state[t][-1][ix].reshape(-1)
            scores = np.repeat(scores, 4, axis=0) + delta[t][ix]
            mask = ((scores @ L + hi[t][ix]) > 0).all(axis=1)
            if not mask.any():
                continue
            q = np.repeat(q, 4, axis=0) + np.tile(
                [[0, 0], [1 << (t - 1), 0], [0, 1 << (t - 1)], [1 << (t - 1), 1 << (t - 1)]],
                (len(q), 1),
            )
            ix = ix[mask]
            scores = scores[mask]
            q = q[mask]
            if t == T:
                assert (scores > 0).all()
                return tuple(q[np.argmax(scores.min(axis=1))].tolist())
            if len(ix) > 200 and t < 12:
                _, ids = np.unique(np.column_stack((ix, scores)), axis=0, return_index=True)
                ix = ix[ids]
                scores = scores[ids]
                q = q[ids]
            alive += len(ix)
            for pos in range(0, len(ix), 2048):
                s = slice(pos, pos + 2048)
                stack.append((t, ix[s], scores[s], q[s]))
        counts.append(alive)
    return ("cover", counts)
