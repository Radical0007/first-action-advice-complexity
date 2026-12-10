"""Exact 3-car projection boxes, menu DP and rational section thresholds."""
from fractions import Fraction


def project(fleet, future):
    c, d, ends, p0 = fleet.caps, fleet.demands, fleet.ends, fleet.p0
    residual = sum(d) - p0
    online = fleet.online
    limits = []
    for cap, end, demand in zip(c, ends, d):
        lo = hi = other_lo = other_hi = 0
        for t, (L, U) in enumerate(future, 1):
            own = cap if end >= t else 0
            other = online[t] - own
            lo += max(0, L - other)
            hi += min(U, own)
            other_lo += max(0, L - own)
            other_hi += min(U, other)
        limits.append([max(0, demand - min(hi, residual - other_lo)),
                       min(cap, demand - max(lo, residual - other_hi))])
    return limits


def action(boxes, mask, p0):
    subset = [box for i, box in enumerate(boxes) if mask >> i & 1]
    lo = [max(b[j][0] for b in subset) for j in range(3)]
    hi = [min(b[j][1] for b in subset) for j in range(3)]
    if any(l > u for l, u in zip(lo, hi)) or not sum(lo) <= p0 <= sum(hi):
        return None
    remain = p0 - sum(lo)
    for i in range(3):
        change = min(remain, hi[i] - lo[i])
        lo[i] += change
        remain -= change
    return lo


def minimum_partition(feasible):
    count = len(feasible) - 1
    costs = [0] + [count + 1] * count
    choices = [0] * (count + 1)
    for mask in range(1, count + 1):
        if feasible[mask]:
            costs[mask], choices[mask] = 1, mask
            continue
        pivot = mask & -mask
        subset = (mask - 1) & mask
        while subset:
            if subset & pivot and feasible[subset]:
                candidate = 1 + costs[mask ^ subset]
                if candidate < costs[mask]:
                    costs[mask], choices[mask] = candidate, subset
            subset = (subset - 1) & mask
    chosen = []
    pending = count
    if costs[-1] > count:
        raise ValueError("set family fails to cover the population")
    while pending:
        take = choices[pending]
        chosen.append(take)
        pending ^= take
    return chosen


def positive_parts(intercepts, slopes):
    """Affines forming the max-envelope of a sum of positive parts for eps>=0."""
    events = sorted((Fraction(a, b), a, b) for a, b in zip(intercepts, slopes) if a > 0 and b > 0)
    const = sum(max(0, a) for a, b in zip(intercepts, slopes) if b == 0)
    a = const + sum(item[1] for item in events)
    b = -sum(item[2] for item in events)
    yield a, b
    cursor = 0
    while cursor < len(events):
        knot = events[cursor][0]
        while cursor < len(events) and events[cursor][0] == knot:
            _, delta_a, delta_b = events[cursor]
            a -= delta_a
            b += delta_b
            cursor += 1
        yield a, b


def symbolic_boxes(fleet, profile):
    all_caps = fleet.online[1:]
    profile = profile[1:]
    result = []
    full = (1 << len(fleet.caps)) - 1

    def upper(mask):
        own = [sum(c for i, (c, end) in enumerate(zip(fleet.caps, fleet.ends))
                   if end >= t and (mask >> i & 1)) for t in range(1, len(profile) + 1)]
        other = [c - z for c, z in zip(all_caps, own)]
        demand = sum(d for i, d in enumerate(fleet.demands) if mask >> i & 1)
        nominal = sum(c for i, c in enumerate(fleet.caps) if mask >> i & 1)
        yield nominal, 0
        yield fleet.p0, 0
        for a, b in positive_parts([p - c for p, c in zip(profile, other)], all_caps):
            yield demand - a, -b
        complement_d = sum(fleet.demands) - demand
        for a, b in positive_parts([c - p for p, c in zip(profile, other)], all_caps):
            yield fleet.p0 - complement_d + sum(other) - a, -b

    for i in range(3):
        mask = 1 << i
        lo = {(fleet.p0 - a, -b) for a, b in upper(full ^ mask)}
        hi = set(upper(mask))
        result.extend((lo, hi))
    return result


def feasible_threshold(lines, p0):
    """Advance to the exact root of violated affine inequalities.

    Each active lower/upper line supplies a globally valid necessary inequality.
    Thus a jump cannot pass the first feasible tolerance.
    """
    e = Fraction(0)
    last_witness = None
    while True:
        num, den = e.numerator, e.denominator

        def score(line):
            a, b = line
            return a * den + b * num

        low = [max(lines[i], key=score) for i in (0, 2, 4)]
        up = [min(lines[i], key=score) for i in (1, 3, 5)]
        constraints = [(a - c, b - d) for (a, b), (c, d) in zip(low, up)]
        constraints.append((sum(a for a, b in low) - p0, sum(b for a, b in low)))
        constraints.append((p0 - sum(a for a, b in up), -sum(b for a, b in up)))
        violating = [(Fraction(a, -b), (a, b)) for a, b in constraints if score((a, b)) > 0 and b < 0]
        if not violating:
            if any(score(v) > 0 for v in constraints):
                raise ValueError("empty three-car section even at unrestricted tolerance")
            return e, last_witness
        e, last_witness = max(violating)


def all_thresholds(fleet, profiles):
    sections = [symbolic_boxes(fleet, p) for p in profiles]
    full = (1 << len(sections)) - 1
    unions = [[set() for _ in range(6)]]
    values = [Fraction(0)]
    witness = [None]
    for mask in range(1, full + 1):
        first = mask & -mask
        one = sections[first.bit_length() - 1]
        joined = [a | b for a, b in zip(one, unions[mask ^ first])]
        e, w = feasible_threshold(joined, fleet.p0)
        unions.append(joined)
        values.append(e)
        witness.append(w)
    return values, witness


def transitions(values):
    """Min-max partition DP. Each cost is an exact threshold rank."""
    epsilons = sorted(set(values))
    rank = {e: i for i, e in enumerate(epsilons)}
    direct = [rank[e] for e in values]
    next_hop = direct[:]
    mins = {}
    population = (len(values) - 1).bit_count()
    for size in range(1, population + 1):
        mins[size] = epsilons[next_hop[-1]]
        if next_hop[-1] == 0:
            break
        previous = next_hop
        next_hop = previous[:]
        for mask in range(1, len(values)):
            best = previous[mask]
            if best == 0:
                continue
            pivot = mask & -mask
            sub = (mask - 1) & mask
            while sub:
                if sub & pivot:
                    best = min(best, max(direct[sub], previous[mask ^ sub]))
                    if best == 0:
                        break
                sub = (sub - 1) & mask
            next_hop[mask] = best
    return mins
