"""Independent small-instance enumeration for the one-remaining-EV corollary.

Slot 0 is the current slot. Only the last EV can charge after slot 1.
For every grid schedule, record the state, profile, and first allocation.
The test compares actual intersections of these sets with the analytic rule.
These finite checks complement the proof for continuous charging rates.
"""

from collections import Counter, defaultdict
from itertools import product
import json


def schedules(a, b, z):
    powers = (range(k + 1) for k in (*a, *b, *z))
    grouped = defaultdict(lambda: defaultdict(set))
    for i, j, k, m, x, y, s, t in product(*powers):
        state = i + j, k + m, x + y + s + t, i + k + x
        grouped[state][j + m + y, s, t].add((i, k, x))
    return grouped


def check(state, future, c):
    demand = state[2]
    lo, hi = (f(p + q for _, p, q in future) for f in (min, max))
    starts = set.union(*future.values())
    common = set.intersection(*future.values())
    assert bool(common) == (hi - lo <= c)
    # Verify the entire interval for every first allocation and every plan.
    for (_, p, q), actions in future.items():
        assert actions == {a for a in starts if 0 <= demand - a[2] - p - q <= c}
    # The two extremal plans may have several possible first allocations.
    # Test all choices of one allocation per endpoint at once.
    if hi - lo > c:
        left = next(a for (_, p, q), a in future.items() if p + q == lo)
        right = next(a for (_, p, q), a in future.items() if p + q == hi)
        assert left.isdisjoint(right)
        assert all(left <= a or right <= a for a in future.values())
    return "one_bit" if hi - lo > c else ("boundary" if hi - lo == c else "below")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to check the enumeration.")
    # Include vehicles arriving or departing in slot 1, partial slots,
    # heterogeneous rates and a late EV with zero power in the current slot.
    early = [((1, 1), (2, 1)), ((2, 0), (0, 1)), ((1, 2), (2, 2))]
    counts = Counter()
    for c in range(1, 4):
        tails = sorted({(c, c), (c, 0), (c, 1), (1, c), (0, c)})
        for (a, b), now, tail in product(early, range(c + 1), tails):
            grid = schedules(a, b, (now, c, *tail))
            for state, future in grid.items():
                counts[check(state, future, c)] += 1
                counts["states"] += 1
                counts["continuations"] += len(future)
                counts["schedules"] += sum(map(len, future.values()))
    assert counts["below"] and counts["boundary"] and counts["one_bit"]
    assert counts["states"] == counts["below"] + counts["boundary"] + counts["one_bit"]
    print(json.dumps(counts, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
