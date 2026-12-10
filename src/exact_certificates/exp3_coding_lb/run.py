"""Integer staircase-code certificates and tolerance-grid data."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, log2
from pathlib import Path
from random import Random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.counts import constant_log2, lower, tight
from common.exact import Fleet, bands, pair
from common.io import Timer, bit_length, emit, open_lines, require, write_csv, write_json, ROOT
from common.verify import integer_plan


OUT = ROOT / "exp3_coding_lb"
SEED = 20261209
WITT_SOURCE = "https://www.sciencedirect.com/science/article/pii/S0012365X16304290"


def staircase(k, word):
    on = []
    previous = 0
    for i, s in enumerate(word, 1):
        count = i - s
        on.extend(range(2 * i - 1, 2 * i - 1 + count - previous))
        previous = count
    plans = [[word[i]] + [int(t in on) for t in range(1, 2 * i + 3)] for i in range(k)]
    power = [sum(row[t] for row in plans if len(row) > t) for t in range(2 * k + 1)]
    return {"word": word, "power": power, "plans": plans, "on_slots": on}


def words_a():
    return [tuple(int(i in support) for i in range(6)) for support in combinations(range(6), 3)]


def words_b():
    return [tuple(int(((x & normal).bit_count() % 2) == parity) for x in range(8))
            for normal in range(1, 8) for parity in (0, 1)]


def words_c():
    # The small Witt design is the supports of the weight-six words of the ternary Golay code.
    p = ((0, 1, 1, 1, 1, 1), (1, 0, 1, 1, 2, 2), (1, 1, 0, 2, 1, 2),
         (1, 1, 2, 0, 2, 1), (1, 2, 1, 2, 0, 1), (1, 2, 2, 1, 1, 0))
    blocks = set()
    for a in product(range(3), repeat=6):
        word = a + tuple(sum(a[i] * p[i][j] for i in range(6)) % 3 for j in range(6))
        if sum(x != 0 for x in word) == 6:
            blocks.add(tuple(int(x != 0) for x in word))
    require(len(blocks) == 132, "small Witt design code cardinality")
    pentads = [part for word in blocks
               for part in combinations([i for i, x in enumerate(word) if x], 5)]
    require(len(pentads) == len(set(pentads)) == comb(12, 5), "Steiner incidence")
    return sorted(blocks)


def code_case(tag, words, epsilon, profiles_file, pairs_file, margins_file):
    k = len(words[0])
    fleet = Fleet((1,) * k, tuple(range(1, k + 1)), tuple(2 * i for i in range(1, k + 1)), k // 2)
    curves = [staircase(k, w) for w in words]
    require(len({tuple(r["power"]) for r in curves}) == len(words), "staircase curve duplication")
    for i, r in enumerate(curves):
        integer_plan(fleet.caps, fleet.demands, fleet.ends, r["power"], 0, 1, r["word"], r["plans"])
        emit(profiles_file, {"case": tag, "index": i, **r})
    scaled, _ = bands(fleet, curves[0]["power"], epsilon)
    future = [bands(fleet, row["power"], epsilon)[1] for row in curves]
    strata = defaultdict(list)
    minimum_gap = None
    for i, j in combinations(range(len(words)), 2):
        dist = sum(a != b for a, b in zip(words[i], words[j]))
        gap = dist - 2 * epsilon * k * (k + 1)
        require(gap > 0, ("nonpositive separation gap", tag, i, j))
        minimum_gap = gap if minimum_gap is None else min(minimum_gap, gap)
        strata[dist].append((i, j))
        emit(margins_file, {"case": tag, "i": i, "j": j, "distance": dist,
                            "gap_num": gap.numerator, "gap_den": gap.denominator})
    sampled = {}
    if tag == "C":
        rng = Random(SEED)
        # Balanced quotas by Hamming distance; exhaust small strata and redistribute their quota.
        counts = dict.fromkeys(sorted(strata), 0)
        while sum(counts.values()) < 200:
            for dist, count in counts.items():
                if sum(counts.values()) < 200 and count < len(strata[dist]):
                    counts[dist] += 1
        for dist, count in counts.items():
            sampled[dist] = sorted(rng.sample(strata[dist], count))
    else:
        sampled = dict(strata)
    min_deficit = None
    for dist, indices in sorted(sampled.items()):
        for i, j in indices:
            result = pair(scaled, future[i], future[j])
            require(not result["compatible"], ("pair not separated", tag, i, j))
            deficit = result["cut"]["deficit"]
            min_deficit = deficit if min_deficit is None else min(min_deficit, deficit)
            emit(pairs_file, {"case": tag, "i": i, "j": j, "distance": dist, **result})
    return {"k": k, "epsilon": str(epsilon), "code_size": len(words), "bits_lower": bit_length(len(words)),
            "min_distance": min(strata), "analytical_pairs": sum(map(len, strata.values())),
            "flow_pairs": sum(map(len, sampled.values())),
            "sample_by_distance": {str(d): len(x) for d, x in sampled.items()},
            "min_separation_margin": str(minimum_gap), "min_hoffman_deficit": min_deficit}


def clones():
    rows = []
    for n in (2, 4, 8, 16):
        m = n // 2
        fleet = Fleet((1,) * n, (1,) * m + (2,) * m, (1,) * m + (3,) * m, m)
        targets = [(m, 0, m, m), (m, 2 * m, 0, 0)]
        exact = [
            [[1, 0] for _ in range(m)] + [[0, 0, 1, 1] for _ in range(m)],
            [[0, 1] for _ in range(m)] + [[1, 1, 0, 0] for _ in range(m)],
        ]
        for eps in map(Fraction, ("24/100", "249/1000", "1/4", "26/100")):
            grown, a = bands(fleet, targets[0], eps)
            _, b = bands(fleet, targets[1], eps)
            result = pair(grown, a, b)
            require(result["compatible"] == (eps >= Fraction(1, 4)), ("clone threshold", n, str(eps)))
            rows.append({"case": "D", "n": n, "clones_per_original": m,
                         "eps_num": eps.numerator, "eps_den": eps.denominator,
                         "power": targets, "zero_plans": exact, **result})
    return rows


def phase_grid():
    rows = []
    for n in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 50, 100):
        for eps in map(Fraction, ("0", ".002", ".005", ".01", ".02", ".05", ".10", ".20", ".25")):
            best, k_best, distance = Fraction(0), 0, 0
            for k in range(2, n + 1, 2):
                d = int(2 * eps * k * (k + 1))
                ball = sum(comb(k // 2, r)**2 for r in range(min(k // 2, d // 2) + 1))
                gv = Fraction(comb(k, k // 2), ball)
                if gv > best:
                    best, k_best, distance = gv, k, d
            cap = None if eps == 0 else constant_log2(eps)
            known = 1 if eps < Fraction(1, 4) else 0
            if eps <= Fraction(1, 50):
                known = max(known, 5 if n >= 6 else 0)
            if eps <= Fraction(1, 100):
                known = max(known, 8 if n >= 12 else 0)
            rows.append({"n": n, "eps_num": eps.numerator, "eps_den": eps.denominator,
                         "epsilon": float(eps), "zero_asymptotic_bits": n * log2(3),
                         "zero_certified_lower_bits": bit_length(lower(n)),
                         "zero_certified_upper_bits": bit_length(tight(n)),
                         "gv_k": k_best, "gv_excluded_distance": distance,
                         "gv_menu_ratio": str(best), "gv_log2_lower": log2(best),
                         "gv_integer_bits_lower": bit_length(-(-best.numerator // best.denominator)),
                         "extra_certified_bits_lower": known, "constant_log2_upper": cap,
                         "combined_log2_upper": log2(tight(n)) if cap is None else min(cap, log2(tight(n)))})
    return rows


def main():
    timer = Timer()
    with open_lines(OUT / "code_curves.jsonl", "w") as curves, \
         open_lines(OUT / "code_hoffman_cuts.jsonl", "w") as cuts, \
         open_lines(OUT / "all_code_separation_margins.jsonl", "w") as margins:
        summary = {key: code_case(key, words(), eps, curves, cuts, margins)
                   for key, words, eps in (("A", words_a, Fraction(1, 50)), ("B", words_b, Fraction(1, 50)),
                                           ("C", words_c, Fraction(1, 100)))}
    rows = clones()
    with open_lines(OUT / "clones.jsonl", "w") as stream:
        for row in rows:
            emit(stream, row)
    write_csv(OUT / "phase_diagram_grid.csv", phase_grid())
    write_json(OUT / "summary.json", {
        "cases": summary, "D": {"fleet_sizes": [2, 4, 8, 16], "exact_threshold": "1/4",
                                "infeasible": 8, "feasible": 8},
        "construction_c": "Weight-six supports of the extended ternary Golay code; checked as S(5,6,12)",
        "construction_c_source": WITT_SOURCE, "case_c_seed": SEED,
        "phase_grid_rows": 117, "flow_solves": sum(s["flow_pairs"] for s in summary.values()) + len(rows),
        "failures": 0, "resources": timer.read(),
    })
    print("EXP-3  completed four exact code and cloning cases.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
