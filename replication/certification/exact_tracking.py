"""Paired comparison for the 40 synthetic fleets in Section VII-A and Appendix E.

Reconstruct exact-tracking lower bounds from the underlying EV data. Each mask
encodes a set J of early slots. Distinct forced first-power vectors at a common
cutoff certify distinct menu entries. We never assume that this menu is minimal.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "experiments" / "menus" / "results"
UNIT = 10_000


def require(statement, *context):
    if not statement:
        raise ValueError(context)


def ticks(value):
    """Recover the integers used by src/common/benchmarks.py before storage."""
    k = round(float(value) * UNIT)
    require(k / UNIT == float(value), "off-grid input", value)
    return k


def fleet(path):
    with np.load(path, allow_pickle=False) as z:
        require(z["ends"].dtype.kind in "iu", "noninteger deadline", path)
        ev = list(zip(map(ticks, z["c"]), map(ticks, z["d"]), map(int, z["ends"]), strict=True))
        p = ticks(z["p0"].item())
    require(len(ev) == 100, path, "expected 100 vehicles")
    require(all(c > 0 and 0 <= t <= 24 and 0 <= d <= (t + 1) * c for c, d, t in ev), path)
    return ev, p


def power(c, d, k):
    """First power if k available slots precede the current slot."""
    return min(c, max(0, d - k * c))


def find_witnesses(ev, p):
    """Generate witnesses without looping over all 2^s masks at each cutoff s.

    A state keeps one representative J for a given |J| and sequence of totals
    forced on successive departure groups. Its future extensions depend on
    these two quantities only. Within a group every component decreases weakly
    in the prefix count, so equal totals give the same vector.

    Extending J by one bit only narrows the possible interval for the initial
    total. Any prefix that fails the bracketing test can therefore be pruned.
    """
    horizon = max(t for _, _, t in ev)
    fixed = sum(d for _, d, t in ev if t == 0)
    states = {((), 0): (fixed, 0)}
    for s in range(1, horizon):
        due = [(c, d) for c, d, t in ev if t == s]
        later = [(c, d, t) for c, d, t in ev if t > s]
        forced = [sum(power(c, d, k) for c, d in due) for k in range(s + 1)]
        low = [sum(power(c, d, k + t - s) for c, d, t in later) for k in range(s + 1)]
        high = [sum(power(c, d, k) for c, d, _ in later) for k in range(s + 1)]
        following = {}
        witnesses = {}
        for (prefix, count), (total, mask) in states.items():
            for bit in (0, 1):
                k = count + bit
                current = total + forced[k]
                if current + low[k] <= p <= current + high[k]:
                    signature = prefix + (forced[k],)
                    subset = mask + (bit << (s - 1))
                    following[signature, k] = current, subset
                    witnesses[signature] = subset
        states = following
        yield s, tuple(witnesses.values())


def certify(ev, p, s, masks):
    """Check all masks independently, with one coordinate per EV.

    For B = J union {0,s+1,...,T}, a greedy schedule that places J first
    and B second attains both set maxima. Slot 0 placed first or last in B\\J
    gives the two end points. An exact replay of any mixture must attain
    both maxima row by row. For T_i <= s the difference fixes x[i,0].
    """
    signatures = set()
    for mask in masks:
        require(0 <= mask < (1 << s), "invalid mask", mask, s)
        high = low = 0
        vector = []
        for c, d, t in ev:
            j = (mask & ((1 << t) - 1)).bit_count()
            b = j + 1 + max(t - s, 0)
            cap_j = min(j * c, d)
            cap_b = min(b * c, d)
            high += min((j + 1) * c, d) - cap_j
            low += cap_b - min((b - 1) * c, d)
            if t <= s:
                vector.append(cap_b - cap_j)
        require(low <= p <= high, "outside bracket", mask, low, p, high)
        signatures.add(tuple(vector))
    require(len(signatures) == len(masks), "repeated forced vector")


def table():
    with (HERE / "continuum" / "cover.csv").open(encoding="utf-8-sig", newline="") as f:
        cover = {row["fleet"]: row for row in csv.DictReader(f)}
    require(len(cover) == 40, "incomplete coverage table")
    rows = []
    for name, known in sorted(cover.items()):
        ev, p = fleet(INPUT / (name + ".npz"))
        s, masks = max(find_witnesses(ev, p), key=lambda item: len(item[1]))
        require(masks, name, "no feasible witnesses")
        certify(ev, p, s, masks)
        size = int(known["universal_min"])
        bits = (size - 1).bit_length()
        require(bits == int(known["bits"]), name, "inconsistent minimum at 2%")
        rows.append({
            "fleet": name,
            "p0_ticks": p,
            "cutoff": s,
            "incompatible_plans": len(masks),
            "exact_bit_lower_bound": (len(masks) - 1).bit_length(),
            "entries_at_2pct": size,
            "bits_at_2pct": bits,
        })
    counts = [row["incompatible_plans"] for row in rows]
    require((min(counts), max(counts)) == (39, 8624), "witness range changed")
    require(Counter(row["bits_at_2pct"] for row in rows) == {0: 6, 1: 33, 2: 1}, "2% counts changed")
    require(any(r["fleet"] == "A106" and r["incompatible_plans"] == 8624
                and r["entries_at_2pct"] == 3 for r in rows), "A106 mismatch")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the comparison instead of testing the archived CSV.")
    args = parser.parse_args()
    rows = table()
    if args.output:
        with args.output.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with (HERE / "exact_tracking.csv").open(encoding="utf8", newline="") as f:
            archived = list(csv.DictReader(f))
        expected = [{key: str(value) for key, value in row.items()} for row in rows]
        require(archived == expected, "per-fleet record changed")
    total = sum(row["incompatible_plans"] for row in rows)
    print(f"Verified {total:,} exact-tracking witnesses on {len(rows)} fleets.")
    print("Each fleet needs at least 6 bits at zero tolerance. A106 needs at least 14.")


if __name__ == "__main__":
    main()
