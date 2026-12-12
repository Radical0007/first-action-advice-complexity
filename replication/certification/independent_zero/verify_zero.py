"""Offline verification of universal singleton certificates. Only NumPy is needed.
Run with python -B verify_zero.py. Paths are relative to this file.
No solver, Pareto pruning, original separation code or held-out plans are used.
"""

from pathlib import Path
from fractions import Fraction
from decimal import Decimal
import csv
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CERT = HERE.parent / "universal"
DATA = ROOT / "experiments" / "menus" / "results"
S = 10**6  # action ticks per original input tick
U = 10**4  # input ticks per physical unit
D = 10**12  # multiplier denominator
hashes = {}


def check(ok, *reason):
    if not ok:
        raise ValueError(reason)


def track(path):
    hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read(tag):
    return json.loads(
        track(CERT / (tag + ".json")).read_text(encoding="utf-8"), parse_float=Decimal
    )


def ints(a):
    check(a.dtype.kind in "iu", a.dtype)
    return list(map(int, a))


def units(array):
    # Exact grid reconstruction with a float round-trip check for stored metadata.
    result = []
    for a in array:
        b = round(float(a) * U)
        check(b / U == float(a), "off input grid", a)
        result.append(b)
    return result


def fleet(tag):
    with np.load(track(DATA / (tag + ".npz")), allow_pickle=False) as ar:
        c, d = units(ar["c"]), units(ar["d"])
        e = ints(ar["ends"])
        (p,) = units([ar["p0"].item()])
        check(ints(ar["train"][:, 0]) == [p] * 50, tag, "p0")
        check(np.array_equal(ar["single"][None, :], ar["menu"]), tag, "singleton source")
        orig = ar["single"]
    with np.load(track(DATA / "certificates" / (tag + ".npz")), allow_pickle=False) as ar:
        check(
            ar["fixed"].shape == (1, 100) and np.array_equal(ar["fixed"], ar["frozen"]),
            tag,
            "fixed vs frozen",
        )
        x = ints(ar["frozen"][0])
    check(len(c) == len(e) == len(d) == 100 and 0 <= min(e) <= max(e) <= 24, tag, "input size")
    check(all(v > 0 and 0 <= b <= (t + 1) * v for v, b, t in zip(c, d, e)), tag, "data")
    # Independently recover the archived integer singleton from its stored fit.
    L = [max(0, b - t * v) * S for v, b, t in zip(c, d, e)]
    H = [min(v, b) * S for v, b in zip(c, d)]
    a = [min(h, max(l, round(float(z) * (U * S)))) for z, l, h in zip(orig, L, H)]
    diff = p * S - sum(a)
    idx = max(range(len(c)), key=lambda j: H[j] - a[j] if diff >= 0 else a[j] - L[j])
    a[idx] += diff
    check(x == a, tag, "integer singleton reconstruction failed")
    # Bounds checked in arbitrary-precision Python before the int64 array operations.
    check(200 * (max(e) + 1) * sum(c) * S < 2**63, tag, "unsafe range")
    return list(zip(c, d, e)), p, x


def valid(rows, p, x):
    check(len(rows) == len(x) and all(type(z) is int for z in x) and sum(x) == p * S, "sum")
    check(
        all(max(0, b - t * v) * S <= z <= min(b, v) * S for (v, b, t), z in zip(rows, x)),
        "action bounds",
    )


def stats(rows, p, x, J):
    # Direct scalar evaluation at one mask, separate from block enumeration.
    k = [(J % (1 << t)).bit_count() for _, _, t in rows]
    w = sum(v * j for (v, _, _), j in zip(rows, k))
    wc = sum(v * (t - j) for (v, _, t), j in zip(rows, k))
    r0 = sum(min(b, v * j) for (v, b, t), j in zip(rows, k))
    r1 = sum(min(b, v * (j + 1)) for (v, b, t), j in zip(rows, k))
    fixed = sum(min(b * S - z, v * j * S) for (v, b, t), z, j in zip(rows, x, k))
    r = min(r0, r1 - p)
    check(fixed <= r * S, "rank")
    return dict(
        mask=J,
        selected=[i + 1 for i in range(max(t for v, b, t in rows)) if J >> i & 1],
        W=w,
        W_complement=wc,
        rank_star=r,
        rank_fixed=fixed,
        signed_gap=50 * (r * S - fixed) - S * min(w, wc),
    )


def tables(rows, actions, lo, hi, offset):
    # All local bit strings. A row ends in exactly one half, so only the
    # low-half popcount is needed when evaluating a high-half partial sum.
    n = 1 << (hi - lo)
    words = np.arange(n, dtype=np.int64)
    k = np.full(n, offset, dtype=np.int64)
    out = np.zeros((3 + len(actions), n), dtype=np.int64)
    for t in range(lo, hi + 1):
        if t > lo:
            k += (words >> (t - lo - 1)) & 1
        if t == lo and lo != 0:
            continue
        for i, (v, b, end) in enumerate(rows):
            if end != t:
                continue
            take = k * v
            out[0] += np.minimum(b, take)
            out[1] += np.minimum(b, take + v)
            out[2] += take
            for col, x in zip(out[3:], actions):
                col += np.minimum(b * S - x[i], take * S)
    return out, k


def enumerate_all(rows, p, actions):
    for x in actions:
        valid(rows, p, x)
    T = max(t for v, b, t in rows)
    h = T // 2
    split = 1 << h
    terminal = (1 << T) - 1
    total = sum(t * v for v, b, t in rows)
    low, counts = tables(rows, actions, 0, h, 0)
    records = [dict(positive=0, zero=0, negative=0, best=-(2**63), mask=0, ties=0) for x in actions]
    pairs = 0
    for count in range(h + 1):
        hi, _ = tables(rows, actions, h, T, count)
        ids = np.flatnonzero(counts == count)
        for pos in range(0, len(ids), 32):
            ix = ids[pos : pos + 32]

            # Cartesian product of every low mask in this block and EVERY high mask.
            def cross(j):
                return low[j, ix, None] + hi[j, None, :]

            w = cross(2)
            band = np.minimum(w, total - w) * S
            rstar = np.minimum(cross(0), cross(1) - p) * S
            pairs += w.size
            for j, rec in enumerate(records):
                gap = (rstar - cross(3 + j)) * 50 - band
                rec["positive"] += int(np.count_nonzero(gap > 0))
                rec["zero"] += int(np.count_nonzero(gap == 0))
                # Empty and full subsets are identities. Check both before
                # excluding them solely from the proper-subset maximum.
                if ix[0] == 0:
                    check(gap[0, 0] == 0, "empty")
                    gap[0, 0] = -(2**63)
                if ix[-1] == split - 1:
                    check(gap[-1, -1] == 0, "full")
                    gap[-1, -1] = -(2**63)
                peak = int(gap.max())
                if peak >= rec["best"]:
                    r, c = divmod(int(gap.argmax()), gap.shape[1])
                    mask = (c << h) + int(ix[r])
                    if peak > rec["best"]:
                        rec.update(best=peak, mask=mask, ties=0)
                    rec["ties"] += int(np.count_nonzero(gap == peak))
    check(pairs == 1 << T, "incomplete enumeration")
    for x, rec in zip(actions, records):
        rec["negative"] = pairs - rec["positive"] - rec["zero"]
        direct = stats(rows, p, x, rec.pop("mask"))
        check(
            direct["signed_gap"] == rec.pop("best") and 0 < direct["mask"] < terminal,
            "scalar crosscheck",
        )
        rec.update(all_subsets=pairs, passes=(rec["positive"] == 0), proper_maximum=direct)
    return records


def reference_plan(rows, p, peak):
    # Realize a maximizing reference exactly using only a physical first-power box
    # and one forward fill per EV in J-first order. All quantities in input ticks.
    chosen = peak["selected"]
    T = max(t for v, b, t in rows)
    order = chosen + [t for t in range(1, T + 1) if t not in chosen]
    first = [max(0, b - v * sum(s <= t for s in chosen)) for v, b, t in rows]
    first = [min(a, v) for a, (v, b, t) in zip(first, rows)]
    diff = p - sum(first)
    for j, (v, b, t) in enumerate(rows):
        change = max(max(0, b - t * v) - first[j], min(diff, min(b, v) - first[j]))
        diff -= change
        first[j] += change
    valid(rows, p, [a * S for a in first])
    curve = [p] + [0] * T
    for a, (v, b, t) in zip(first, rows):
        left = b - a
        for slot in order:
            if slot <= t:
                cur = min(v, left)
                curve[slot] += cur
                left -= cur
        check(left == 0, "undelivered")
    check(sum(curve[t] for t in chosen) == peak["rank_star"], "not maximizing")
    check(sum(curve) == sum(b for v, b, t in rows), "mass")
    return curve


def dual_check(rows, p, certificate):
    # All sizes here refer to input ticks, not action ticks. Use positive
    # multipliers for <= rows. No calls to the generator's LP or row builder.
    n = len(rows)
    masks = certificate["cuts"]
    weights = [-z for z in certificate["dual_ub"]]
    y = certificate["dual_eq"]
    check(all(type(z) is int for z in weights + masks + [y]), "non-integer weights")
    check(
        len(weights) == n + len(masks) and min(weights) >= 0 and len(set(masks)) == len(masks),
        "bad dual",
    )
    check(certificate["denominator"] == U * D, "scale")
    mu = weights[:n]
    active = []
    for mask, lam in zip(masks, weights[n:]):
        check(0 < mask < (1 << max(t for v, b, t in rows)), "improper cut")
        if not lam:
            continue
        slots = [slot for slot in range(1, mask.bit_length() + 1) if mask >> (slot - 1) & 1]
        kk = [sum(i <= t for i in slots) for v, b, t in rows]
        A = sum(min(b, k * v) for k, (v, b, t) in zip(kk, rows))
        B = sum(min(b, (k + 1) * v) for k, (v, b, t) in zip(kk, rows)) - p
        W = min(
            sum(v * (t - k if complement else k) for k, (v, b, t) in zip(kk, rows))
            for complement in (False, True)
        )
        active.append((mask, lam, kk, A, min(A, B), W))
    check(len(active) == 2 and all(l == y > 0 for q, l, k, A, R, W in active), "unexpected support")
    mass = sum(l * W for q, l, k, A, R, W in active)
    constant = y * p + sum(l * (R - A) for q, l, k, A, R, W in active)
    bound = constant
    # A second proof ignores all auxiliary dual variables and rounding:
    # sum the two unweighted rank losses, subtract sum(a)-p, and minimize
    # each scalar piecewise linear function on its own physical interval.
    direct = p + sum(R for q, l, k, A, R, W in active)
    for j, (v, b, t) in enumerate(rows):
        lo, hi = max(0, b - t * v), min(b, v)
        m, r = divmod(b, v)
        alpha = sum(l for q, l, k, A, R, W in active if k[j] >= m) - y - mu[j]
        beta = mu[j] - sum(l for q, l, k, A, R, W in active if k[j] == m)
        bound += min(alpha * lo, alpha * hi) + min(0, beta * r)
        knots = {lo, hi}
        for q, l, k, A, R, W in active:
            kink = b - k[j] * v
            if lo <= kink <= hi:
                knots.add(kink)
        direct += min(-a - sum(min(b - a, k[j] * v) for q, l, k, A, R, W in active) for a in knots)
    eta_coeff = U * D - mass
    num = bound + min(0, eta_coeff)
    den = U * D
    check(num == certificate["numerator"] and 50 * num > den, "dual failed", num)
    width = sum(W for q, l, k, A, R, W in active)
    check(
        width > 0 and 50 * direct > width and direct * den >= num * width,
        "independent two-cut proof",
    )
    return dict(
        cut_count=len(masks),
        nonzero_auxiliary=sum(u != 0 for u in mu),
        nonzero_cuts=[dict(mask=q, weight=l, rank_star=R, min_W=W) for q, l, k, A, R, W in active],
        eta_coefficient=eta_coeff,
        constant=constant,
        box_min_including_constant=bound,
        numerator=num,
        denominator=den,
        strict_margin_50num_minus_den=50 * num - den,
        direct_two_cut_numerator=direct,
        direct_two_cut_denominator=width,
        direct_two_cut_fraction=str(Fraction(direct, width)),
        direct_margin_50num_minus_den=50 * direct - width,
    )


def run():
    with track(DATA / "fleets.csv").open(encoding="utf-8-sig", newline="") as stream:
        tags = [
            r["fleet"]
            for r in csv.DictReader(stream)
            if r["split"] == "new" and int(r["entries"]) == 1
        ]
    summary = read("summary")
    check(
        len(set(tags)) == len(tags) == len(summary) == 8
        and set(tags) == {r["fleet"] for r in summary},
        "cohort",
    )
    results = {}
    for tag in sorted(tags):
        orig = next(r for r in summary if r["fleet"] == tag)
        proof = read(tag)
        rows, p, x = fleet(tag)
        actions = [x]
        if "x" in proof:
            actions.append(proof["x"])
        checks = enumerate_all(rows, p, actions)
        first = checks[0]
        peak = first["proper_maximum"]
        check(
            peak["signed_gap"] == orig["initial_gap"] and first["passes"] == orig["initial_pass"],
            tag,
            "initial gap",
        )
        out_T = max(t for v, b, t in rows)
        check(
            0 < orig["initial_subset"] < (1 << out_T) - 1
            and stats(rows, p, x, orig["initial_subset"])["signed_gap"] == peak["signed_gap"],
            tag,
            "initial subset",
        )
        out = dict(T=out_T, n=len(rows), p0=p, original=first)
        if not first["passes"]:
            out["violating_reference"] = reference_plan(rows, p, peak)
        if len(checks) == 2:
            second = checks[1]
            check(
                second["passes"]
                and second["proper_maximum"]["signed_gap"] == proof["max_signed_gap"],
                tag,
                "witness",
            )
            out.update(
                witness=second, witness_is_original=(actions[0] == actions[1]), zero_bits=True
            )
        else:
            dual = dual_check(rows, p, proof)
            check(
                Decimal(dual["numerator"]) / dual["denominator"] == orig["lower_bound"],
                tag,
                "reported lower bound",
            )
            check(len(proof["cuts"]) == orig["cut_count"], tag, "reported support")
            for cut in dual["nonzero_cuts"]:
                detail = stats(rows, p, x, cut["mask"])
                check(
                    detail["rank_star"] == cut["rank_star"]
                    and min(detail["W"], detail["W_complement"]) == cut["min_W"],
                    "scalar dual check",
                )
                cut["maximizing_reference"] = reference_plan(rows, p, detail)
            out.update(dual=dual, zero_bits=False)
        check(out["zero_bits"] == orig["sufficient"], tag, "conclusion")
        results[tag] = out
        print(
            tag,
            "initial violations",
            first["positive"],
            "universal singleton",
            out["zero_bits"],
            flush=True,
        )
    calls = [r[key] for r in results.values() for key in ("original", "witness") if key in r]
    totals = dict(
        originals=len(tags),
        original_pass=sum(r["original"]["passes"] for r in results.values()),
        witness_pass=sum("witness" in r for r in results.values()),
        impossible_by_dual=sum("dual" in r for r in results.values()),
        subset_action_pairs=sum(j["all_subsets"] for j in calls),
    )
    check((totals["witness_pass"], totals["impossible_by_dual"]) == (6, 2), "cohort sizes")
    track(Path(__file__).resolve())
    report = dict(
        status="verified",
        totals=totals,
        units=dict(
            input_ticks_per_unit=U,
            action_ticks_per_unit=U * S,
            rank_star_W_p0_and_reference="input ticks",
            rank_fixed="action ticks",
            signed_gap="(50*(rank_star-rank_fixed) - min(W,W_complement)) in action ticks",
            masks="bit 0 is slot 1",
            proper_maximum="excludes empty and full sets only",
        ),
        results=results,
        sha256_relative_to_replication=dict(sorted(hashes.items())),
    )
    (HERE / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(totals)


if __name__ == "__main__":
    run()
