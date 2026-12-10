"""Solver-free checks of serialized integer plans and cuts.

Network definitions below are independent of the generating solver.
"""
from .io import require


def integer_plan(caps, demands, ends, target, num, den, action, plan, scale=None):
    scale = den if scale is None else scale
    require(scale > 0 and len(plan) == len(action) == len(caps), "plan shape")
    require(len(target) == max(ends) + 1, "target horizon")
    power = [0] * len(target)
    for c, d, end, a, row in zip(caps, demands, ends, action, plan):
        require(len(row) == end + 1 and row[0] == a and sum(row) == d * scale, "row balance")
        require(all(type(x) is int and 0 <= x <= c * scale for x in row), "integer power bound")
        for t, x in enumerate(row):
            power[t] += x
    require(power[0] == target[0] * scale, "exact first total")
    for t, (observed, desired) in enumerate(zip(power[1:], target[1:]), 1):
        capacity = sum(c for c, end in zip(caps, ends) if t <= end)
        require(den * abs(observed - desired * scale) <= num * capacity * scale,
                ("band violation", t))


def pair_edges(caps, demands, ends, p0, profiles, num, den):
    left, right = profiles
    total = (sum(demands) - p0) * den
    yield "D", "S", total, total
    for t, (a, b) in enumerate(zip(left[1:], right[1:], strict=True), 1):
        c = sum(cap for cap, end in zip(caps, ends) if t <= end)
        for u, v, p in [("S", f"u{t}", a), (f"v{t}", "D", b)]:
            yield u, v, max(0, p * den - c * num), min(c * den, p * den + c * num)
    for i, (c, d, end) in enumerate(zip(caps, demands, ends)):
        yield f"a{i}", f"b{i}", max(0, d - c) * den, min(end * c, d) * den
        for t in range(1, end + 1):
            yield f"u{t}", f"a{i}", 0, c * den
            yield f"b{i}", f"v{t}", 0, c * den


def hoffman(edges, cut):
    edges = list(edges)
    side = set(cut["side"])
    nodes = {node for u, v, _, _ in edges for node in (u, v)}
    require(len(side) == len(cut["side"]) and side <= nodes, "unknown or duplicate cut nodes")
    entering = sum(lo for u, v, lo, _ in edges if u not in side and v in side)
    leaving = sum(hi for u, v, _, hi in edges if u in side and v not in side)
    require(entering == cut["lower_in"] and leaving == cut["upper_out"]
            and entering - leaving == cut["deficit"] > 0, "non-strict or misreported Hoffman cut")
    return entering - leaving


def pair_result(caps, demands, ends, p0, targets, num, den, record):
    if record["compatible"]:
        require(len(record["plans"]) == 2, "missing pair plan")
        for target, plan in zip(targets, record["plans"], strict=True):
            integer_plan(caps, demands, ends, target, num, den, record["first"], plan)
        return 0
    return hoffman(pair_edges(caps, demands, ends, p0, targets, num, den), record["cut"])
