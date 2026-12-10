def anchored_coloring(graph, packing, k, groups_cache, solve_missing=None):
    """Enumerate all compatible partitions, fixing colors of a packing by relabeling."""
    incompatible = [sum(1 << i for i, flag in enumerate(row) if flag) for row in graph]
    unassigned = tuple(set(range(len(graph))) - set(packing))
    population = [1 << i for i in packing] + [0] * (k - len(packing))
    nodes = 0

    def search(groups, pending):
        nonlocal nodes
        nodes += 1
        if not pending:
            return True
        domains = [(sum(1 << j for j, m in enumerate(groups) if not m & incompatible[i]), i)
                   for i in pending]
        allowed, vertex = min(domains, key=lambda v: (
            v[0].bit_count(), -incompatible[v[1]].bit_count(), v[1]))
        remainder = tuple(i for i in pending if i != vertex)
        for j in range(k):
            if not allowed >> j & 1:
                continue
            new = groups[j] | (1 << vertex)
            proof = groups_cache.get(new)
            if proof is None and solve_missing is not None:
                proof = solve_missing(new)
                groups_cache[new] = proof
            if proof is None or proof["kind"] == "point":
                if search(groups[:j] + [new] + groups[j+1:], remainder):
                    return True
        return False

    return search(population, unassigned), nodes
