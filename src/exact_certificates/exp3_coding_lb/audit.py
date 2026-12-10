"""Verify the physical staircase witnesses, all analytical gaps, and exact pair cuts."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.io import audit_main, records, require, CERTIFICATES
from common.verify import integer_plan, pair_result


OUT = CERTIFICATES / "exp3_coding_lb"
CASE = {"A": (6, 20, 50, 190), "B": (8, 14, 50, 91), "C": (12, 132, 100, 200)}


def audit():
    words = {}
    trajectories = {}
    pentads = Counter()
    for r in records(OUT / "code_curves.jsonl"):
        tag, i = r["case"], r["index"]
        k, count, _, _ = CASE[tag]
        c, d, ends = [1] * k, list(range(1, k + 1)), list(range(2, 2 * k + 1, 2))
        key = tag, i
        require(0 <= i < count and key not in words and len(r["word"]) == k
                and sum(r["word"]) == k // 2 and set(r["word"]) <= {0, 1}, "word identity")
        words[key], trajectories[key] = r["word"], r["power"]
        integer_plan(c, d, ends, r["power"], 0, 1, r["word"], r["plans"])
        online = [sum(end >= t for end in ends) for t in range(2 * k + 1)]
        require(r["power"][0] == k // 2 and all(p in (0, online[t]) for t, p in enumerate(r["power"][1:], 1)),
                "curve is not an ON/OFF target")
        for j, bit in enumerate(r["word"], 1):
            require(sum(p != 0 for p in r["power"][1:2 * j + 1]) == j - bit, "incorrect staircase prefix")
        if tag == "C":
            pentads.update(combinations([j for j, bit in enumerate(r["word"]) if bit], 5))
    require(len(words) == 166 and len(pentads) == comb(12, 5)
            and set(pentads.values()) == {1}, "Steiner population")
    expected = {(tag, i, j) for tag, (_, m, _, _) in CASE.items() for i, j in combinations(range(m), 2)}
    for r in records(OUT / "all_code_separation_margins.jsonl"):
        tag, i, j = r["case"], r["i"], r["j"]
        expected.remove((tag, i, j))
        k, _, den, _ = CASE[tag]
        distance = sum(x != y for x, y in zip(words[tag, i], words[tag, j]))
        gap = Fraction(distance * den - 2 * k * (k + 1), den)
        require(distance == r["distance"] and Fraction(r["gap_num"], r["gap_den"]) == gap > 0,
                "wrong analytic gap")
    require(not expected, "missing analytic pair")
    seen = set()
    data = Counter()
    for r in records(OUT / "code_hoffman_cuts.jsonl"):
        tag, i, j = r["case"], r["i"], r["j"]
        k, count, den, _ = CASE[tag]
        key = tag, i, j
        require(0 <= i < j < count and key not in seen and not r["compatible"], "bad pair receipt")
        seen.add(key)
        pair_result([1] * k, list(range(1, k + 1)), list(range(2, 2 * k + 1, 2)), k // 2,
                    [trajectories[tag, i], trajectories[tag, j]], 1, den, r)
        distance = sum(x != y for x, y in zip(words[tag, i], words[tag, j]))
        require(distance == r["distance"], "wrong certificate stratum")
        data[tag] += 1
    require(all(data[tag] == v[-1] for tag, v in CASE.items()), "code cut counts")
    clone_keys = {(n, eps) for n in (2, 4, 8, 16)
                  for eps in map(Fraction, (".24", ".249", ".25", ".26"))}
    d_plans = d_cuts = 0
    for r in records(OUT / "clones.jsonl"):
        n, eps = r["n"], Fraction(r["eps_num"], r["eps_den"])
        clone_keys.remove((n, eps))
        m = n // 2
        c, d, ends = [1] * n, [1] * m + [2] * m, [1] * m + [3] * m
        p = [[m, 0, m, m], [m, 2 * m, 0, 0]]
        require(r["power"] == p and r["compatible"] == (eps >= Fraction(1, 4)), "clone condition")
        for target, plan in zip(p, r["zero_plans"], strict=True):
            integer_plan(c, d, ends, target, 0, 1, [x[0] for x in plan], plan)
        gap = pair_result(c, d, ends, m, p, eps.numerator, eps.denominator, r)
        d_cuts += bool(gap)
        d_plans += 2 * (not gap)
    require(not clone_keys and d_plans == 16 and d_cuts == 8, "clone evidence counts")
    return {"code_plans": len(words), "analytical_pairs": 8927, "code_cuts": dict(data),
            "clone_original_plans": 32, "clone_positive_plans": d_plans, "clone_cuts": d_cuts}


if __name__ == "__main__":
    audit_main(OUT, audit)
