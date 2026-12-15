"""Advance information on 30 September: exact critical tolerances.

All quantities are energies in kWh per half-hour. The two allocations and
the matching prefix are certified in evening_exact.py. This script checks
the timing bound and a causal policy for every feasible continuation of
that prefix. The default run uses only the Python standard library. With
--source PATH it also tests the two extreme requests by a full-day LP
with a common charging history, using the processed inputs.
"""

import argparse
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(root=HERE):
    raw = json.loads((root / "evening_exact.json").read_text(encoding="utf8"))
    exact = {k: F(v) for k, v in raw.items()}
    replay = json.loads((root / "evening.json").read_text(encoding="utf8"))
    return exact, replay


def vertices(a, b, low, high):
    """Vertices of [0,a] x [0,b] intersected with low <= x+y <= high."""
    pairs = set(product([0, a], [0, b]))
    for z in (low, high):
        pairs.update((x, z - x) for x in (0, a))
        pairs.update((z - y, y) for y in (0, b))
    return sorted((x, y) for x, y in pairs if 0 <= x <= a and 0 <= y <= b and low <= x + y <= high)


def audit(x, obs):
    from evening_exact import audit as check_plan

    check_plan(x, obs)
    c, w, site = x["port_limit"], x["online_after_1900"], x["site_limit"]
    lo, hi = x["tail_min"], x["tail_max"]
    gap = hi - lo - c
    # The Ramp reference attains its largest change from 18:00 to 18:30.
    # At fixed prefix a larger tail total lowers the 18:30 request one for one.
    u0 = x["energy_1830"]
    assert x["energy_1800"] - u0 == x["ramp"]
    assert x["total_from_1800"] - x["energy_1800"] - u0 == lo
    # Exactly one car remains after 19:00. Its window is uninterrupted.
    # The first tail slot is full length and the next is partial.
    assert c < w < 2 * c and site == 52 * c and x["energy_1830"] >= w
    limits = (c, w - c)
    assert len(obs["online_kwh"]) == 6
    assert all(abs(float(a) - b) < 1e-9 for a, b in zip((*limits, 0, 0), obs["online_kwh"][2:]))
    assert 0 <= lo < hi <= w and 0 < gap < c
    assert hi - c <= lo + c
    # The residual needed by the survivor at 18:30 is either lo+c or hi.
    # No information is needed if we take their midpoint and correct later.
    r = (lo + c + hi) / 2
    assert min(limits) > max(r - c, w - r)
    assert 0 < lo < r - c < r < hi
    online_eps, site_eps = gap / (2 * w), gap / (2 * site)
    assert site_eps < F(1, 50) < online_eps
    # At 18:30 all other cars have to finish. The required tail energy E
    # is determined by the current request. No later request is observed.
    remaining = x["total_from_1800"] - x["energy_1800"]
    assert remaining - lo == x["energy_1830"]
    # Linear constraints on an affine schedule need only be checked at
    # the vertices of the three strips. Adjacent strips share edges.
    counts, checked = [], set()
    attained = {"online": F(0), "site": F(0)}
    for a, b in ((lo, r - c), (r - c, r), (r, hi)):
        points = vertices(*limits, a, b)
        assert len(points) >= 3
        counts.append(len(points))
        for target in points:
            checked.add(target)
            request = remaining - sum(target)
            energy = remaining - request
            assert x["energy_1800"] - request == x["ramp"] + energy - lo
            assert (x["energy_1800"] - request <= x["ramp"]) == (energy == lo)
            corrected = min(r, max(r - c, energy))
            shift = corrected - energy
            now = r - corrected
            later = [p + shift * u / w for p, u in zip(target, limits)]
            assert abs(shift) <= gap / 2
            assert 0 <= now <= c and all(0 <= p <= u for p, u in zip(later, limits))
            assert now + sum(later) == r
            assert remaining - r + now == request - shift
            for p, q, u in zip(target, later, limits):
                assert abs(q - p) <= online_eps * u and abs(q - p) <= site_eps * site
            # The physical capacity at 18:30 is at least the feasible Ramp request.
            assert abs(shift) <= online_eps * x["energy_1830"]
            assert abs(shift) <= site_eps * site
            attained["online"] = max(attained["online"], abs(shift) / w)
            attained["site"] = max(attained["site"], abs(shift) / site)
            # Exact tracking with one bit. The tie interval is nonempty.
            residue = lo + c if energy <= lo + c else hi
            assert 0 <= residue - energy <= c
            assert (remaining - residue) + (residue - energy) == request
    assert attained == {"online": online_eps, "site": site_eps}
    assert {lo, hi} <= {sum(t) for t in checked}
    return dict(
        tail_range_kwh=[float(lo), float(hi)],
        largest_ramp_kw=float(2 * x["ramp"]),
        min_ramp_tail_kwh=float(lo),
        midpoint_kwh=float(r),
        maximum_shift_kwh=float(gap / 2),
        vertices_by_strip=counts,
        distinct_vertices=len(checked),
        online_threshold=str(online_eps),
        site_threshold=str(site_eps),
        online_percent=float(100 * online_eps),
        site_percent=float(100 * site_eps),
    )


def compare_lp(source, cert):
    """Independent two-profile LP. Coupling is enforced even in earlier slots."""
    from continuation import case, np, plan_set, replay
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    cap, demand, shape, _ = case(source, 13, replay.REGIMES[0])
    anchor = next(q for label, q, *_ in plan_set(cap, demand, shape) if label == "ramp")
    x, obs = load()
    alt = anchor.copy()
    alt[22:] = obs["alternative_kwh"]
    assert max(abs(anchor[22:] - obs["ramp_kwh"])) < 1e-8
    # Allocate one common copy of each EV-slot variable up to the chosen
    # decision, and independent copies thereafter. The optimizer is free
    # to deviate within the band on the common history except at the opening.
    n, T = cap.shape
    assert T == 28 and np.count_nonzero(cap[:, 24:].sum(axis=1)) == 1
    result = {}
    for through in (21, 22):
        pointers, bounds, row, col, val = {}, [], [], [], []
        for k in (0, 1):
            for i, s in zip(*np.nonzero(cap)):
                if k and s <= through:
                    pointers[k, i, s] = pointers[0, i, s]
                else:
                    pointers[k, i, s] = len(bounds)
                    bounds.append((0, cap[i, s]))
                j = pointers[k, i, s]
                row.extend([k * n + i, 2 * n + k * T + s])
                col.extend([j, j])
                val.extend([1, 1])
        m = len(bounds)
        matrix = coo_matrix((val, (row, col)), shape=(2 * n + 2 * T, m)).tocsr()
        mat = matrix.toarray()
        totals = mat[2 * n:]
        requests = np.r_[anchor, alt]
        eq = np.column_stack([np.vstack([mat[:2 * n], totals[0]]), np.zeros(2 * n + 1)])
        values = np.r_[demand, demand, anchor[0]]
        for key, weight in (("online", cap.sum(axis=0)), ("site", np.full(T, float(x["site_limit"])))):
            lhs = np.column_stack([np.vstack([totals, -totals]), -np.tile(weight, 4)])
            rhs = np.r_[requests, -requests]
            sol = linprog(np.r_[np.zeros(m), 1.0], lhs, rhs, eq, values,
                          bounds=bounds + [(0, None)], method="highs",
                          options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
            assert sol.success, sol.message
            assert max(abs(eq @ sol.x - values)) < 1e-8 and max(lhs @ sol.x - rhs) < 1e-8
            assert min(sol.x) >= -1e-8 and max(sol.x[:-1] - np.array(bounds)[:, 1]) <= 1e-8
            expected = 0.0 if through == 21 else cert[key + "_percent"] / 100
            assert abs(sol.fun - expected) <= 1e-9
            result[("1730" if through == 21 else "1800") + "_" + key] = 100 * sol.fun
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    cert = audit(*load())
    if args.source:
        cert["joint_lp_percent"] = compare_lp(args.source, cert)
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
