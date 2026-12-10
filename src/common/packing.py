"""Explicit pairwise-incompatible packing witnesses."""


def greedy_packing(incompatible):
    count = len(incompatible)
    edges = [sum(1 << j for j, linked in enumerate(row) if linked) for row in incompatible]
    order = sorted(range(count), key=lambda i: (-edges[i].bit_count(), i))
    best = []
    for start in order:
        clique = [start]
        available = edges[start]
        while available and len(clique) + available.bit_count() > len(best):
            candidates = [i for i in order if available & (1 << i)]
            new = max(candidates, key=lambda i: (available & edges[i]).bit_count())
            clique.append(new)
            available &= edges[new]
        if len(clique) > len(best):
            best = clique
        if len(best) == count:
            break
    return sorted(best)
