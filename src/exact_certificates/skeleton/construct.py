"""Geometry and feasible schedules using exact units of 1/20."""
from itertools import product


def intersections(caps, residues, p0):
    marks = [tuple(sorted({0,c,r})) for c,r in zip(caps,residues)]
    pts = {v: ("vertex", -1) for v in product(*marks) if sum(v) == p0}
    for j, levels in enumerate(marks):
        choices = marks[:j] + [(0,)] + [(0,caps[i]) for i in range(j+1,len(caps))]
        for fixed in product(*choices):
            value = p0-sum(fixed)
            for left, right in zip(levels, levels[1:]):
                if left < value < right:
                    point = fixed[:j]+(value,)+fixed[j+1:]
                    if point in pts:
                        raise ArithmeticError("duplicated edge interior")
                    pts[point] = ("edge", j)
    return sorted(pts.items())


def realize(caps, residues, action):
    n = len(caps)
    bad = [i for i in range(n) if action[i] not in (0,residues[i],caps[i])]
    if len(bad) > 1:
        raise ValueError("more than one exceptional vehicle")
    j = bad[0] if bad else n
    tied = 8*(j+1) if j < n else None
    high, previous = [], 0
    for i, (c,r,a) in enumerate(zip(caps,residues,action,strict=True)):
        m = 4*(i+1)
        if i < j:
            k = m-1 if a == c else m+1 if a == 0 else m
        elif i == j:
            k = m - int(a > r)
        else:
            if a not in (0,c):
                raise ValueError("late vehicle has an interior residue")
            k = m-2 if a == c else m+1
        band = [t for t in range(8*i+1, 8*(i+1)+1) if t != tied]
        if not 0 <= k-previous <= len(band):
            raise ValueError("incompatible priorities")
        high.extend(band[:k-previous])
        previous = k
    high_set = set(high)
    horizon = 8*n
    plans = []
    power = [0]*(horizon+1)
    for i,(c,r,a) in enumerate(zip(caps,residues,action,strict=True),1):
        end = 8*i
        remaining = 4*i*c+r
        plan = [0]*(end+1)
        for t in high:
            if t <= end:
                assigned = min(remaining, c)
                plan[t] = assigned
                remaining -= assigned
        has_tie = tied is not None and tied <= end
        block = min(remaining, (1+int(has_tie))*c)
        if not 0 <= a <= min(block,c) or not 0 <= block-a <= (c if has_tie else 0):
            raise ValueError("target incompatible with equal-weight slots")
        plan[0] = a
        if has_tie:
            plan[tied] = block-a
        remaining -= block
        for t in range(1,end+1):
            if t != tied and t not in high_set:
                assigned = min(remaining,c)
                plan[t] = assigned
                remaining -= assigned
        if remaining != 0:
            raise ValueError("constructed plan fails demand")
        for t,x in enumerate(plan):
            power[t] += x
        plans.append(plan)
    return power, plans, high, tied
