"""Finite checks for the horizon argument in Section IV-C. Standard library only."""

from itertools import combinations, product


def layers(t):
    return [(m, d + 1 - m) for d in range(1, t + 1) for m in range(1, d + 1)]


def staircase(word):
    marks = set()
    count = 0
    for d, bit in enumerate(word, 1):
        count += bit
        for m in range(1, d + 1):
            # The two prefix maxima for the unit-rate lower-bound fleet.
            first = min(m, count + 1) - min(m, count)
            assert first == (m > count)
            if first:
                marks.add((m, d + 1 - m))
    return frozenset(marks)


def moves(word):
    for i in range(len(word) - 1):
        if word[i : i + 2] == (1, 0):
            yield word[:i] + (0, 1) + word[i + 2 :]
    if word[-1]:
        yield word[:-1] + (0,)


def closed(subset, cells):
    return all(x < m or y > h or (x, y) in subset
               for m, h in subset for x, y in cells)


def check(t):
    cells = layers(t)
    sets = {w: staircase(w) for w in product((0, 1), repeat=t)}
    assert len(set(sets.values())) == 2**t
    assert all(closed(s, cells) for s in sets.values())
    if t <= 5:
        all_subsets = (frozenset(v) for n in range(len(cells) + 1)
                       for v in combinations(cells, n))
        assert {s for s in all_subsets if closed(s, cells)} == set(sets.values())

    incoming = dict.fromkeys(sets, 0)
    edges = []
    image = set(sets.values())
    for word, s in sets.items():
        by_single_cell = {s | {c} for c in cells if c not in s and s | {c} in image}
        assert {sets[v] for v in moves(word)} == by_single_cell
        for v in moves(word):
            incoming[v] += 1
            edges.append((word, v))
    imbalance = {w: len(list(moves(w))) - incoming[w] for w in sets}
    assert all(imbalance[w] == w[0] + w[-1] - 1 for w in sets)
    assert sum(v for v in imbalance.values() if v > 0) == 2 ** (t - 2)
    totals = [len(s) for s in sets.values()]
    assert max(totals.count(p) for p in set(totals)) * (len(cells) + 1) >= 2**t

    if t <= 4:
        # Include zero-rated cells, requests exactly at vertices and partial draws.
        values = (0, 1, 2) if t < 4 else (0, 1)
        for caps in product(values, repeat=len(cells)):
            rates = dict(zip(cells, caps))
            weight = {w: sum(2 * rates[c] for c in s) for w, s in sets.items()}
            for twice_p in range(2 * sum(caps) + 1):
                n = sum(weight[u] <= twice_p < weight[v] for u, v in edges)
                assert n == sum(imbalance[w] for w in sets if weight[w] <= twice_p)
                assert n <= 2 ** (t - 2)
                assert (n == 0) == (twice_p == 2 * sum(caps))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for this test.")
    for horizon in range(2, 12):
        check(horizon)
    print("Verified staircases and transitions through 11 future slots.")
