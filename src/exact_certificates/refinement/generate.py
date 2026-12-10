"""Refine the two open archived E5 menu intervals for the figure, without editing the sweep."""
import os
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from common.exact import bands, schedule
from common.fibers import FiberLP
from common.instances import E5, input_curves
from common.io import CERTIFICATES, ROOT, Timer, emit, open_lines, read_json, records, require, write_json
from common.verify import integer_plan


from exact_certificates.refinement.coloring import anchored_coloring

OUT = ROOT / "refinement"


class CoverModel:
    def __init__(self, fiber, incompatible, packing, k):
        self.fiber = fiber
        self.groups = k
        self.count = len(fiber.lo)
        self.dim = fiber.n - 1
        self.nvar = self.dim * k
        self.x = {}
        self.lower, self.upper = [], []
        self.constr_r, self.constr_v, self.constr_a = [], [], []
        self.build(incompatible, packing)

    def row(self, terms, lower=-np.inf, upper=np.inf):
        i = len(self.lower)
        self.lower.append(lower)
        self.upper.append(upper)
        for column, coefficient in terms:
            if coefficient:
                self.constr_r.append(i)
                self.constr_v.append(column)
                self.constr_a.append(coefficient)

    def build(self, incompatible, packing):
        fiber = self.fiber
        lo, hi = fiber.lo, fiber.hi
        dim, k = self.dim, self.groups
        anchors = {vertex: color for color, vertex in enumerate(packing)}
        lo_by_color = np.vstack([lo[packing], np.tile(lo.min(axis=0), (k-len(packing), 1))])
        hi_by_color = np.vstack([hi[packing], np.tile(hi.max(axis=0), (k-len(packing), 1))])
        self.variable_lo = []
        self.variable_hi = []
        for lo_j, hi_j in zip(lo_by_color, hi_by_color, strict=True):
            for q in (1, 2, 4, 8):
                self.variable_lo.append(lo_j[q-1])
                self.variable_hi.append(hi_j[q-1])
        for j in range(k):
            for normal, lower, upper in zip(fiber.normals, lo_by_color[j], hi_by_color[j], strict=True):
                self.row(list(zip(range(j*dim, (j+1)*dim), normal)), lower, upper)
        for i in range(self.count):
            local = []
            for j in range(k):
                if i in anchors and anchors[i] != j:
                    continue
                if j < len(packing) and incompatible[i, packing[j]]:
                    continue
                if (np.maximum(lo_by_color[j], lo[i]) > np.minimum(hi_by_color[j], hi[i])).any():
                    continue
                y = self.nvar + len(self.x)
                self.x[i, j] = y
                local.append((y, 1))
                for normal, ll, uu, active_ll, active_uu in zip(
                        fiber.normals, lo[i], hi[i], lo_by_color[j], hi_by_color[j], strict=True):
                    terms = list(zip(range(j*dim, (j+1)*dim), normal))
                    if uu < active_uu:
                        self.row(terms + [(y, active_uu - uu)], upper=active_uu)
                    if ll > active_ll:
                        self.row(terms + [(y, active_ll - ll)], lower=active_ll)
            require(local, ("no admissible color", i, k))
            self.row(local, 1, 1)
        for i, v in combinations(range(self.count), 2):
            if incompatible[i, v]:
                for j in range(k):
                    if (i, j) in self.x and (v, j) in self.x:
                        self.row([(self.x[i, j], 1), (self.x[v, j], 1)], upper=1)
        self.variable_lo += [0.] * len(self.x)
        self.variable_hi += [1.] * len(self.x)

    def solve(self, seconds):
        n = self.nvar + len(self.x)
        A = coo_matrix((self.constr_a, (self.constr_r, self.constr_v)), shape=(len(self.lower), n)).tocsr()
        return milp(np.zeros(n), integrality=np.r_[np.zeros(self.nvar), np.ones(len(self.x))],
                    bounds=Bounds(self.variable_lo, self.variable_hi),
                    constraints=LinearConstraint(A, self.lower, self.upper),
                    options={"time_limit": seconds, "mip_rel_gap": 0.})


def test(eps, sweep_directory=CERTIFICATES / "exp2_tol_sweep" / "raw", output=OUT):
    label = f"E5_{eps.numerator}_{eps.denominator}"
    row = read_json(sweep_directory / f"{label}.json")
    packing = row["packing"]["members"]
    prior = row["row"]
    curves = input_curves("E5")
    targets = [x["power"] for x in curves]
    future = [bands(E5, p, eps)[1] for p in targets]
    scaled = E5.scaled(eps.denominator)
    fiber = FiberLP(scaled, future)
    graph = np.zeros((len(targets), len(targets)), dtype=bool)
    for r in records(sweep_directory / f"{label}_pairs.jsonl.gz"):
        if not r["compatible"]:
            graph[r["i"], r["j"]] = graph[r["j"], r["i"]] = True
    require(all(graph[i, j] for i, j in combinations(packing, 2)), "packing is not pairwise separated")
    results = []
    upper = prior["menu_upper"]
    file = None
    for k in range(len(packing), upper):
        stamp = perf_counter()
        model = CoverModel(fiber, graph, packing, k)
        answer = model.solve(20.0)
        results.append({"k": k, "status": int(answer.status), "wall_s": perf_counter() - stamp,
                        "variables": model.nvar + len(model.x), "constraints": len(model.lower)})
        if answer.x is None:
            continue
        members = [[i for (i, j), y in model.x.items() if j == slot and answer.x[y] > .5] for slot in range(k)]
        groups = [g for g in members if g]
        require(sorted(i for g in groups for i in g) == list(range(len(targets))), "incomplete menu")
        upper = len(groups)
        file = f"{label}_refined_plans.jsonl.gz"
        with open_lines(output / file, "w") as fp:
            for j, group in enumerate(groups):
                proof = fiber.test(fiber.lo[group].max(axis=0), fiber.hi[group].min(axis=0))
                require(proof["kind"] == "point", "MILP common action has no exact rational primal")
                q, den = proof["q"], proof["den"]
                a = q + [scaled.p0 * den - sum(q)]
                for i in group:
                    plan, cut = schedule(scaled.scaled(den), [(a*den, b*den) for a,b in future[i]], first=a)
                    require(cut is None, "exact E5 refined transportation infeasible")
                    integer_plan(E5.caps, E5.demands, E5.ends, targets[i], eps.numerator, eps.denominator,
                                 a, plan, scale=den * eps.denominator)
                    emit(fp, {"code": j, "curve": i, "first": a, "scale": eps.denominator * den, "plan": plan})
        break
    def intersection_certificate(mask):
        members = [i for i in range(len(targets)) if mask >> i & 1]
        return fiber.test(fiber.lo[members].max(axis=0), fiber.hi[members].min(axis=0))

    lower = len(packing)
    exact_search = []
    store = {}
    for k in range(lower, upper):
        feasible, nodes = anchored_coloring(graph, packing, k, store, intersection_certificate)
        exact_search.append({"k": k, "nodes": nodes, "feasible": feasible})
        if feasible:
            break
        lower = k + 1
    negative_archive = None
    if exact_search:
        negative_archive = f"{label}_rejected_groups.jsonl"
        with open_lines(output / negative_archive, "w") as fp:
            for mask, proof in sorted(store.items()):
                if proof["kind"] != "point":
                    emit(fp, {"mask": mask, "proof": proof})
    return {"epsilon": float(eps), "exact_fraction": str(eps), "previous": [len(packing), prior["menu_upper"]],
            "menu_lower": lower, "menu_upper": upper, "exact": lower == upper,
            "packing": packing, "attempts": results, "exact_search": exact_search,
            "negative_group_archive": negative_archive, "refined_primal_archive": file}




def main():
    clock = Timer()
    results = [test(Fraction(1, 200)), test(Fraction(1, 100))]
    write_json(OUT / "e5_refinement.json", {"results": results, "resources": clock.read()})
    for r in results:
        print(f"E5 {r['epsilon']:.1%}: [{r['menu_lower']}, {r['menu_upper']}], exact={r['exact']}.", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
