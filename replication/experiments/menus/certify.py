"""Integer 2% threshold checks, independent of floating-point LP tolerances.
Post hoc feasibility search is isolated from the locked validation scores.
"""

from run import OUT, UNIT, fit, score, require, Transport, np, csv, json

Q = 10**12
S = 10**6  # first powers in units of 1/(S*UNIT)


def dot(x, y):
    return sum(int(a) * int(b) for a, b in zip(x.ravel(), y.ravel(), strict=True))


def rational_lower(z, c, d, e, train):
    # Floor dual feasible for the Lagrangian after minimizing over the box.
    # y is free for equalities, u,v nonpositive for upper/lower inequalities.
    L, H = train.shape
    y0, *ys = [int(round(float(v) * Q)) for v in z["eq_dual"]]
    y = np.array(ys, dtype=object).reshape(L, len(c))
    u, v = np.array([min(0, int(round(float(v) * Q))) for v in z["ub_dual"]], dtype=object).reshape(
        2, L, H
    )
    online = c @ (e[:, None] >= np.arange(1, H + 1))
    total = y0 * int(z["train"][0, 0]) + dot(y.sum(axis=0), d) + dot(u - v, train)
    za = -y0 - y.sum(axis=0)
    total += dot(za, np.where(za < 0, np.minimum(c, d), np.maximum(0, d - c * e)))
    # All tail variables lie in [0,c_i]. The last variable is tolerance in [0,1].
    for i, T in enumerate(e):
        zx = -y[:, i, None] - u[:, :T] + v[:, :T]
        total += int(c[i]) * sum(min(0, int(a)) for a in zx.flat)
    total += min(0, Q * UNIT + dot((u + v).sum(axis=0), online))
    return total


def round_first(a, c, d, e, p0):
    lo, hi = S * np.maximum(0, d - c * e), S * np.minimum(c, d)
    x = np.clip(np.rint(a * (UNIT * S)).astype("int64"), lo, hi)
    diff = int(p0) * S - int(x.sum())
    i = np.argmax(hi - x if diff >= 0 else x - lo)
    x[i] += diff
    require(x.sum() == p0 * S and np.all((x >= lo) & (x <= hi)), "invalid first allocation")
    return x


def passes(c, d, e, X, P):
    # Dynamic program on J (lower-band cut) and J^c (upper-band cut).
    # All integer terms in these instances are safely below signed int64 limits.
    L, H = P.shape
    require(
        int(c.sum()) * S * 50 * (H + 1) < 10**17 and int(d.sum()) * S * 50 < 10**17, "int range"
    )
    require(int(P.max()) <= int(c.sum()) and int(P.min()) >= 0, "request range")
    Z = 50 * (S * d - X)
    low = high = np.zeros((L, 1), dtype=np.int64)
    for t in range(1, H + 1):
        r = e == t
        phi = np.minimum(Z[r, None], 50 * S * c[r, None] * np.arange(t + 1)).sum(axis=0)
        C = S * c[e >= t].sum()
        p = 50 * S * P[:, t - 1, None]

        def shift(stay, take):
            return (
                np.concatenate(
                    (stay[:, :1], np.maximum(stay[:, 1:], take[:, :-1]), take[:, -1:]), axis=1
                )
                - phi
            )

        low = shift(low, low + p - C)
        high = shift(high - p - C, high)
    return (low.max(axis=1) <= 0) & (high.max(axis=1) + Z.sum() <= 0)


def alternative(z, c, d, e, P):
    # Isolate the second training witness from the original fit and test scores.
    c, d = c / UNIT, d / UNIT
    tr = Transport(c, e)
    g = score(tr, d, z["first"] / UNIT, P / UNIT)
    dist = g + g.T
    i, j = z["seeds"]
    s = dist[i] < dist[j]
    return np.stack(
        [
            fit(tr, d, float(z["p0"]), P[ids] / UNIT, str(ix), {}, [])
            for ix, ids in enumerate((s, ~s))
        ]
    )


def check(file):
    with np.load(file) as archive:
        z = dict(archive)
    c, d = [np.rint(z[v] * UNIT).astype("int64") for v in ("c", "d")]
    e = z["ends"]
    p0 = z["train"][0, 0]
    H = int(e.max())
    P = z["train"][:, 1 : H + 1]
    lb = rational_lower(z, c, d, e, P)
    require(
        abs(lb / (Q * UNIT) - json.loads(file.with_suffix(".json").read_text())[0]["lp"]) < 1.0e-6,
        "dual check",
    )

    def integer(menu):
        return np.stack([round_first(a, c, d, e, p0) for a in menu])

    orig = integer(z["menu"])
    b = integer(z["single"][None])
    N = len(orig)
    require(N == 1 or 50 * lb > UNIT * Q, "dual bound inconclusive")
    cover = lambda menu: np.vstack([passes(c, d, e, x, P) for x in menu]).any(axis=0)
    train_count = int(cover(orig).sum())
    witness = orig if train_count == len(P) else integer(alternative(z, c, d, e, P))
    require(cover(witness).all(), "no two-entry witness")
    test = z["test"][:, 1 : H + 1]
    if len(test):
        expected = z["test_errors"] <= 0.02 + 1.0e-10
        calc = np.vstack([passes(c, d, e, x, test) for x in np.vstack([b, orig])])
        require(np.array_equal(calc, expected), "rounded threshold changed")
    np.savez_compressed(OUT / "certificates" / file.name, witness=witness, frozen=orig, fixed=b)
    return dict(
        fleet=file.stem,
        minimum=N,
        lower_numerator=lb,
        denominator=UNIT * Q,
        locked_training_pass=train_count,
        certified_training_pass=len(P),
        extra_witness=int(train_count < len(P)),
        test_checks=(N + 1) * len(test),
    )


if __name__ == "__main__":
    (OUT / "certificates").mkdir(exist_ok=True)
    rows = [check(file) for file in sorted(OUT.glob("[AB]???.npz"))]
    require(len(rows) == 40, "missing data")
    with (OUT / "certificates.csv").open("w", encoding="utf8", newline="") as st:
        w = csv.DictWriter(st, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        "Certified", len(rows), "finite menus;", sum(r["test_checks"] for r in rows), "test checks."
    )
    print("Separate training witness", [r for r in rows if r["extra_witness"]])
