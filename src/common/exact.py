"""Exact network certificates in common integer units."""
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Fleet:
    caps: tuple
    demands: tuple
    ends: tuple
    p0: int

    @property
    def online(self):
        return tuple(sum(c for c, end in zip(self.caps, self.ends) if end >= t)
                     for t in range(max(self.ends) + 1))

    def scaled(self, factor):
        return Fleet(tuple(c * factor for c in self.caps),
                     tuple(d * factor for d in self.demands), self.ends, self.p0 * factor)


def bands(fleet, profile, epsilon):
    """Return the scaled fleet and its integer future bands."""
    num, den = epsilon.numerator, epsilon.denominator
    lower = [max(0, p * den - c * num) for p, c in zip(profile[1:], fleet.online[1:])]
    upper = [min(c * den, p * den + c * num) for p, c in zip(profile[1:], fleet.online[1:])]
    return fleet.scaled(den), list(zip(lower, upper))


@dataclass
class Edge:
    end: int
    reverse: int
    room: int


class Dinic:
    def __init__(self, count):
        self.graph = [[] for _ in range(count)]

    def add(self, start, end, capacity):
        if not isinstance(capacity, int) or capacity < 0:
            raise ValueError(("noninteger or negative capacity", capacity))
        direct = Edge(end, len(self.graph[end]), capacity)
        reverse = Edge(start, len(self.graph[start]), 0)
        self.graph[start].append(direct)
        self.graph[end].append(reverse)
        return direct

    def max_flow_cut(self, source, sink, limit):
        graph = self.graph
        sent = 0
        while sent < limit:
            level = [-1] * len(graph)
            level[source] = 0
            queue = deque([source])
            while queue:
                node = queue.popleft()
                for edge in graph[node]:
                    if edge.room and level[edge.end] < 0:
                        level[edge.end] = level[node] + 1
                        queue.append(edge.end)
            if level[sink] < 0:
                return sent, {i for i, depth in enumerate(level) if depth >= 0}
            cursor = [0] * len(graph)

            def augment(node, amount):
                if node == sink:
                    return amount
                while cursor[node] < len(graph[node]):
                    edge = graph[node][cursor[node]]
                    if edge.room and level[edge.end] == level[node] + 1:
                        pushed = augment(edge.end, min(amount, edge.room))
                        if pushed:
                            edge.room -= pushed
                            graph[edge.end][edge.reverse].room += pushed
                            return pushed
                    cursor[node] += 1
                return 0

            while sent < limit and (pushed := augment(source, limit - sent)):
                sent += pushed
        return sent, {source}


def circulate(arcs):
    """Return original arc flows or the strict Hoffman cut of a transformed min cut."""
    nodes = sorted({node for u, v, _, _ in arcs for node in (u, v)})
    index = {node: j for j, node in enumerate(nodes)}
    source, sink = len(nodes), len(nodes) + 1
    network = Dinic(sink + 1)
    balance = [0] * len(nodes)
    edges = []
    for u, v, lo, hi in arcs:
        if not isinstance(lo, int) or not 0 <= lo <= hi:
            raise ValueError(("invalid lower bound", u, v, lo, hi))
        start, end = index[u], index[v]
        edges.append(network.add(start, end, hi - lo))
        balance[start] -= lo
        balance[end] += lo
    needed = sum(max(0, amount) for amount in balance)
    for node, amount in enumerate(balance):
        if amount > 0:
            network.add(source, node, amount)
        elif amount < 0:
            network.add(node, sink, -amount)
    sent, reachable = network.max_flow_cut(source, sink, needed)
    if sent != needed:
        side = {node for node in nodes if index[node] in reachable}
        lower_in = sum(lo for u, v, lo, _ in arcs if u not in side and v in side)
        upper_out = sum(hi for u, v, _, hi in arcs if u in side and v not in side)
        deficit = needed - sent
        if lower_in - upper_out != deficit:
            raise ArithmeticError("Hoffman cut disagrees with max-flow deficit")
        return None, {"side": sorted(side), "lower_in": lower_in, "upper_out": upper_out,
                      "deficit": deficit, "required": needed, "max_flow": sent}
    return {(u, v): hi - e.room for (u, v, _, hi), e in zip(arcs, edges)}, None


def pair(fleet, left, right):
    """Two future bands and a common first action. The shared arcs carry residual energy."""
    total = sum(fleet.demands) - fleet.p0
    arcs = [("D", "S", total, total)]
    for t, ((lo, hi), (lo2, hi2)) in enumerate(zip(left, right, strict=True), 1):
        arcs.extend([("S", f"u{t}", lo, hi), (f"v{t}", "D", lo2, hi2)])
    for i, (c, t_end, d) in enumerate(zip(fleet.caps, fleet.ends, fleet.demands)):
        a, b = f"a{i}", f"b{i}"
        arcs.append((a, b, max(0, d - c), min(t_end * c, d)))
        for t in range(1, t_end + 1):
            arcs.extend([(f"u{t}", a, 0, c), (b, f"v{t}", 0, c)])
    flows, cut = circulate(arcs)
    if cut is not None:
        return {"compatible": False, "cut": cut}
    action = [d - flows[f"a{i}", f"b{i}"] for i, d in enumerate(fleet.demands)]
    plans = [
        [[action[i]] + [flows[f"u{t}", f"a{i}"] for t in range(1, end + 1)]
         for i, end in enumerate(fleet.ends)],
        [[action[i]] + [flows[f"b{i}", f"v{t}"] for t in range(1, end + 1)]
         for i, end in enumerate(fleet.ends)],
    ]
    return {"compatible": True, "first": action, "plans": plans}


def schedule(fleet, future_bands, first=None, threshold=None):
    """One scenario. A threshold is (group of vehicles, minimum total for their first slot)."""
    total = sum(fleet.demands)
    arcs = [("D", "S", total, total), ("t0", "D", fleet.p0, fleet.p0)]
    arcs.extend((f"t{t}", "D", low, high)
                for t, (low, high) in enumerate(future_bands, 1))
    members = set()
    if threshold is not None:
        members, lower = threshold
        arcs.append(("gate", "t0", lower, max(total, lower)))
    for i, (cap, demand, end) in enumerate(zip(fleet.caps, fleet.demands, fleet.ends)):
        car = f"i{i}"
        arcs.append(("S", car, demand, demand))
        lo, hi = (0, cap) if first is None else (first[i], first[i])
        if hi > cap:
            raise ValueError(("invalid first action", i, hi, cap))
        arcs.append((car, "gate" if i in members else "t0", lo, hi))
        arcs.extend((car, f"t{t}", 0, cap) for t in range(1, end + 1))
    flows, cut = circulate(arcs)
    if cut is not None:
        return None, cut
    plans = []
    for i, end in enumerate(fleet.ends):
        car = f"i{i}"
        plans.append([flows[car, "gate" if i in members else "t0"]] +
                     [flows[car, f"t{t}"] for t in range(1, end + 1)])
    return plans, None
