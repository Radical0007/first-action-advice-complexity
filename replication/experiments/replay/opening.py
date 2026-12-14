"""Certify opening allocations over all feasible plans on the 20 nominal days.

The complete session windows are fixed before this particular coverage test.
Quantities are energies in half-hour slots. Only aggregate results are saved.
The separation LP uses floating point. The final cut tests and bounds use
integer representations of the binary input numbers, including the first
request returned by the reference optimizer. See replication/README.md.
"""

import argparse
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from continuation import (
    DT,
    case,
    check,
    load,
    np,
    output,
    plan_set,
    replay,
    rollout,
    solve,
    sparse,
)

HERE = Path(__file__).resolve().parent
NOMINAL = replay.REGIMES[0]
BAND = Fraction(1, 50)
EPS = 1e-8


def bits(mask, n):
    return [(mask >> j) & 1 for j in range(n)]


def frontier(items):
    """Nondominated score pairs, sorted by increasing first component."""
    saved = []
    for x, y, mask in sorted(items, reverse=True):
        if not saved or y > saved[-1][1]:
            saved.append((x, y, mask))
    return saved[::-1]


def max_gap(terms, part=None):
    """Maximize the smaller of two additive scores over subsets.

    k counts selected future slots. 'early' requires a selected slot
    strictly before noon (the first nine future slots), 'late' excludes all
    such slots. These two restrictions are used only to find candidates.
    """
    dp = [[(0, 0, 0)]]
    for j, values in enumerate(terms):
        nxt = [[] for _ in range(j + 2)]
        for k, items in enumerate(dp):
            for b in (0, 1):
                if part == "late" and j < 9 and b:
                    continue
                if part == "early" and j == 8 and k + b == 0:
                    continue
                x, y = values[k][b]
                nxt[k + b].extend((u + x, v + y, mask | (b << j)) for u, v, mask in items)
        dp = [frontier(group) for group in nxt]
    return max((min(x, y), mask) for group in dp for x, y, mask in group)


def violating(terms):
    """Enumerate every mask with two strictly positive scores.

    A suffix frontier is a bound for a subtree. No actual mask with
    a positive pair of scores is removed by the dominance test.
    """
    n = len(terms)
    suffix = [None] * (n + 1)
    suffix[n] = [([0], [0])] * (n + 1)
    for j in reversed(range(n)):
        table = []
        for k in range(j + 1):
            vals = []
            for b in (0, 1):
                x, y = terms[j][k][b]
                xx, yy = suffix[j + 1][k + b]
                vals.extend((x + u, y + v, 0) for u, v in zip(xx, yy))
            front = frontier(vals)
            table.append(([x for x, _, _ in front], [y for _, y, _ in front]))
        suffix[j] = table

    def visit(j, k, mask, x, y):
        xx, yy = suffix[j][k]
        r = bisect_right(xx, -x)
        if r == len(xx) or yy[r] <= -y:
            return
        if j == n:
            yield mask, min(x, y)
            return
        for b in (0, 1):
            u, v = terms[j][k][b]
            yield from visit(j + 1, k + b, mask | (b << j), x + u, y + v)

    return visit(0, 0, 0, 0, 0)


class Opening:
    """Current-session thresholds and total online energy limits, in exact units."""

    def __init__(self, cap, demand, p0, rating):
        self.scale = max(
            [1 << 72] + [float(v).as_integer_ratio()[1] for v in [*cap.flat, *demand, p0, rating]]
        )
        self.cap = [[self.units(v) for v in row] for row in cap]
        self.need = list(map(self.units, demand))
        self.p = self.units(p0)
        self.open = [i for i, row in enumerate(self.cap) if row[0] > 0]
        self.t = cap.shape[1] - 1
        self.n = len(self.open)
        self.online = [sum(col) for col in list(zip(*self.cap))[1:]]
        self.d = [self.need[i] for i in self.open]
        self.c = [self.cap[i] for i in self.open]
        self.lo = [max(0, d - sum(c[1:])) for d, c in zip(self.d, self.c)]
        self.hi = [min(c[0], d) for d, c in zip(self.d, self.c)]
        check(sum(self.lo) <= self.p <= sum(self.hi), "opening total")
        check(all(0 <= r <= sum(c) for r, c in zip(self.need, self.cap)), "demand")
        full = self.units(rating)
        self.end = []
        for row in self.c:
            j = max(k for k, value in enumerate(row) if value)
            self.end.append(j)
            check(all(x == full for x in row[1:j]), "partial interior slot")
        self.by_end = []
        for j in range(1, self.t + 1):
            group = [i for i in range(self.n) if self.end[i] == j]
            cut = [
                [[self.theta(i, k * full + b * self.c[i][j]) for i in group] for b in (0, 1)]
                for k in range(j)
            ]
            self.by_end.append((group, cut))

    def units(self, value):
        n, d = float(value).as_integer_ratio()
        check(self.scale % d == 0, "dyadic input")
        return n * (self.scale // d)

    def project(self, proposal):
        # Restore the exact initial sum after the floating-point LP.
        x = [
            min(u, max(low, round(float(v) * self.scale)))
            for v, low, u in zip(proposal, self.lo, self.hi)
        ]
        delta = self.p - sum(x)
        for i in range(self.n):
            move = max(self.lo[i] - x[i], min(self.hi[i] - x[i], delta))
            x[i] += move
            delta -= move
        check(
            sum(x) == self.p and max(abs(a / self.scale - b) for a, b in zip(x, proposal)) < 1e-7,
            "repair",
        )
        return x

    def theta(self, i, room):
        return min(self.hi[i], max(self.lo[i], self.d[i] - room))

    def cut(self, mask):
        which = bits(mask, self.t)
        w = sum(v for v, b in zip(self.online, which) if b)
        theta = [
            self.theta(i, sum(v for v, b in zip(c[1:], which) if b)) for i, c in enumerate(self.c)
        ]
        return theta, min(w, sum(self.online) - w)

    def terms(self, x, eps, side):
        """Each departing EV contributes to the two sides of the cut only once.

        For thresholds h, the rank gap is min(sum(x-h)+, sum(h-x)+),
        with each positive part taken before summation. Subtract eps W
        on either the set (side=0) or the complement (side=1).
        """
        den = eps.denominator
        num = eps.numerator
        table = []
        for w, (group, cuts) in zip(self.online, self.by_end):
            rows = []
            for cut in cuts:
                items = []
                for b in (0, 1):
                    penalty = num * w * int(side != b)
                    diff = [x[i] - h for i, h in zip(group, cut[b])]
                    items.append(
                        (
                            den * sum(z for z in diff if z > 0) - penalty,
                            -den * sum(z for z in diff if z < 0) - penalty,
                        )
                    )
                rows.append(items)
            table.append(rows)
        return table

    def separate(self, x, eps, part=None):
        return max(max_gap(self.terms(x, eps, side), part) for side in (0, 1))

    def all_failures(self, x):
        out = {}
        for side in (0, 1):
            for mask, excess in violating(self.terms(x, BAND, side)):
                out[mask] = max(out.get(mask, 0), excess)
        return out

    def worst(self, x):
        """Exact worst relative deviation for one proposed allocation."""
        ratio = Fraction(0)
        for _ in range(100):
            value, mask = self.separate(x, ratio)
            if value <= 0:
                return ratio
            theta, w = self.cut(mask)
            gap = sum(max(0, a - h) for a, h in zip(x, theta)) - max(0, self.p - sum(theta))
            check(w > 0 and Fraction(gap, w) > ratio, "strict ratio improvement")
            ratio = Fraction(gap, w)
        raise ArithmeticError("ratio search")

    def rank(self, mask):
        indices = [j + 1 for j, b in enumerate(bits(mask, self.t)) if b]
        a = b = 0
        for d, c in zip(self.need, self.cap):
            room = sum(c[j] for j in indices)
            a += min(d, room)
            b += min(d, room + c[0])
        return min(a, b - self.p)


class Fit:
    """Cutting-plane LP for the least possible tolerance of one first action."""

    def __init__(self, fleet):
        self.f = fleet
        self.count = fleet.n + 1
        self.coords = []
        self.rhs = []
        self.rows = {}

    def add(self, mask):
        f = self.f
        theta, w = f.cut(mask)
        high = [i for i, h in enumerate(theta) if h == f.lo[i]]
        free = [i for i, h in enumerate(theta) if f.lo[i] < h < f.hi[i]]
        r = len(self.rhs)
        check(mask not in self.rows and w > 0, "separating cut")
        self.rows[mask] = (r, high, free)
        # sum (x_i - theta_i)_+ <= (p0 - sum theta)_+ + tolerance * w
        self.rhs.append((max(0, f.p - sum(theta)) + sum(theta[i] for i in high)) / f.scale)
        self.coords.append((r, f.n, -w / f.scale))
        self.coords.extend((r, i, 1.0) for i in high)
        for i in free:
            k = len(self.rhs)
            self.rhs.append(theta[i] / f.scale)
            self.coords.extend([(r, self.count, 1.0), (k, i, 1.0), (k, self.count, -1.0)])
            self.count += 1

    def lp(self):
        f = self.f
        bounds = [(low / f.scale, u / f.scale) for low, u in zip(f.lo, f.hi)]
        bounds.extend([(0, None)] * (self.count - f.n))
        i, j, v = zip(*self.coords)
        ub = sparse.csr_matrix((v, (i, j)), shape=(len(self.rhs), self.count))
        c = np.zeros(self.count)
        c[f.n] = 1.0
        eq = sparse.csr_matrix(np.r_[np.ones(f.n), np.zeros(self.count - f.n)])
        res = solve(c, A_eq=eq, b_eq=[f.p / f.scale], A_ub=ub, b_ub=self.rhs, bounds=bounds)
        check(res.success, res.message)
        return res

    def dual(self, res):
        """An exact lower bound from integer-weighted necessary inequalities.

        For each mask assign a nonnegative weight to its cut. Any fraction
        of that weight is valid on each positive-part term. Minimize the
        resulting linear form over the first box with the prescribed sum.
        """
        f = self.f
        if res is None or res.fun <= 1e-12:
            return Fraction(0)
        weights = [max(0, round(-float(x) * (1 << 56))) for x in res.ineqlin.marginals]
        den = rhs = 0
        cost = [0] * f.n
        for mask, (r, high, free) in self.rows.items():
            theta, w = f.cut(mask)
            lam = weights[r]
            den += lam * w
            rhs += lam * max(0, f.p - sum(theta))
            for i in high:
                cost[i] += lam
                rhs += lam * theta[i]
            for j, i in enumerate(free):
                a = min(lam, weights[r + 1 + j])
                rhs += a * theta[i]
                cost[i] += a
        left = f.p - sum(f.lo)
        minimum = sum(k * v for k, v in zip(cost, f.lo))
        for i in sorted(range(f.n), key=cost.__getitem__):
            add = min(left, f.hi[i] - f.lo[i])
            minimum += cost[i] * add
            left -= add
        check(den > 0 and left == 0, "dual certificate")
        return max(Fraction(0), Fraction(minimum - rhs, den))

    def run(self, part=None):
        f = self.f
        share = (f.p - sum(f.lo)) / max(1, sum(f.hi) - sum(f.lo))
        x = f.project([(low + share * (u - low)) / f.scale for low, u in zip(f.lo, f.hi)])
        res = None
        for _ in range(300):
            ratio = Fraction(float(res.fun)) if res is not None else Fraction(0)
            excess, mask = f.separate(x, ratio, part)
            if excess <= EPS * ratio.denominator * f.scale:
                if part:
                    return x
                upper = f.worst(x)
                lower = self.dual(res)
                check(0 <= upper - lower < Fraction(1, 10**8), "optimal tolerance interval")
                check(upper <= BAND or lower > BAND, "classifying 2%")
                return lower, upper
            self.add(mask)
            res = self.lp()
            x = f.project(res.x[: f.n])
        raise ArithmeticError("cut limit")


def incompatible(f):
    """Lower bound from individually maximizing two windows on September 9."""
    j, k = 1, (1 << 19) | (1 << 20) | (1 << 21)
    w = f.cut(j)[1] + f.cut(k)[1]
    h = 0
    for d, c in zip(f.need, f.cap):
        a, b = c[1], sum(c[20:23])
        u = min(c[0], d)
        low = max(0, d - sum(c[1:]))
        h += min(u + a + b, d + min(a, b), 2 * d - low)
    r, s = f.rank(j), f.rank(k)
    gap = f.p + r + s - h
    check(Fraction(gap, w) > BAND, "two-window obstruction")
    return {
        "window_1_kwh": r / f.scale,
        "window_2_kwh": s / f.scale,
        "common_upper_kwh": (h - f.p) / f.scale,
        "required_gap_kwh": gap / f.scale,
        "allowed_gap_kwh": w / (50 * f.scale),
    }


def cover_pair(f):
    """Try two fits, then certify by the full joint criterion in Proposition 2."""
    a, b = (Fit(f).run(part) for part in ("late", "early"))
    left, right = f.all_failures(a), f.all_failures(b)
    check(left and right, "each singleton fails separately")
    rank = lru_cache(maxsize=None)(f.rank)
    maximum = max(
        g + h + 50 * (rank(j & k) + rank(j | k) - rank(j) - rank(k))
        for j, g in left.items()
        for k, h in right.items()
    )
    check(maximum <= 0, "joint criterion")
    return {
        "failed_cuts_a": len(left),
        "failed_cuts_b": len(right),
        "largest_joint_gap_kwh": maximum / (50 * f.scale),
    }


def run_open(source, root=HERE):
    records = [r for r in load(root / "slots.csv") if r["regime"] == NOMINAL]
    results = []
    for i in range(20):
        cap, d, shape, factor = case(source, i, NOMINAL)
        rating = replay.CAP_KW * DT * factor
        rates = np.full(len(d), rating)
        memo = {}
        for choice, p, _, _ in plan_set(cap, d, shape):
            opening = float(p[0])
            if choice == "published":
                check(
                    abs(opening / DT - float(records[28 * i]["target_kw"])) < EPS,
                    "original first request",
                )
            if opening not in memo:
                f = Opening(cap, d, opening, rating)
                llf = rollout(cap, d, p, rates, replay.METHODS[:1])[0, 0]
                proposed = f.project(llf[f.open])
                worst = f.worst(proposed)
                low, up = Fit(f).run()
                check(worst >= low, "LLF versus optimum")
                extra = dict.fromkeys(
                    (
                        "window_1_kwh",
                        "window_2_kwh",
                        "common_upper_kwh",
                        "required_gap_kwh",
                        "allowed_gap_kwh",
                        "failed_cuts_a",
                        "failed_cuts_b",
                        "largest_joint_gap_kwh",
                    ),
                    "",
                )
                if low > BAND:
                    check(i == 3 and choice == "published", "unexpected hard case")
                    extra.update(incompatible(f))
                    extra.update(cover_pair(f))
                memo[opening] = dict(
                    p0_kw=opening / DT,
                    llf_pct=float(100 * worst),
                    optimum_lower_pct=float(100 * low),
                    optimum_upper_pct=float(100 * up),
                    bits=int(low > BAND),
                    **extra,
                )
            results.append(dict(day=i + 1, reference=choice, **memo[opening]))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new CSV file")
    args = ap.parse_args()
    tab = run_open(args.source)
    output(args.out, tab)
    print("Exact cut comparisons completed for", len(tab), "opening requests.")
