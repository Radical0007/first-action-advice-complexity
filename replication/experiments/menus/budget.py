"""State-only comparisons. All used the same anchor, grid, tie rule and test plans."""

from run import OUT, UNIT, EPS, TOL, Transport, require, csv, np, score, ProcessPoolExecutor
from fleet_and_dispatch.round3.menus import build, dispatch, PORTFOLIO, A4C, TIME
from fleet_and_dispatch.exp5b_anchored_controller.anchored import select_anchored_code


def one(path):
    with np.load(path) as z:
        c, d, e, p0, test = [z[k] for k in ("c", "d", "ends", "p0", "test")]
    tr = Transport(c, e)
    targets = test[:, 1 : tr.horizon + 1] / UNIT
    lo, hi = np.maximum(0, d - e * c), np.minimum(c, d)
    bound = lo, hi
    anchor = dispatch(TIME, c, e, d, p0, bound)
    pairs = [(TIME, 0)] + [(m, k) for m in (A4C, PORTFOLIO) for k in range(1, 5)]
    menus = [build(m, c, e, d, p0, k, TIME, None, bound) if k else anchor[None] for m, k in pairs]
    union, pos = np.unique(np.vstack(menus), axis=0, return_inverse=True)
    require(
        np.all(union >= lo - 1e-10)
        and np.all(union <= hi + 1e-10)
        and np.max(np.abs(union.sum(axis=1) - p0)) < 1e-10,
        "physical bounds",
    )
    prices = score(tr, d, union, targets)
    result = []
    offset = 0
    raw = {}
    for (m, k), menu in zip(pairs, menus):
        require(np.array_equal(menu[0], anchor) and len(menu) <= 2**k, "anchor or budget")
        g = prices[pos.reshape(-1)[offset : offset + len(menu)]]
        offset += len(menu)
        chosen = np.array([select_anchored_code(menu, s, anchor)[0] for s in g.T])
        err = g[chosen, np.arange(len(chosen))]
        require(np.all(err <= g[0] + 1e-12), "regression")
        i = int(np.argmin(abs(err - EPS)))
        lp = tr.direct_minimax(np.maximum(0.0, d - menu[chosen[i]]), targets[i])
        require(abs(err[i] - lp) < 1e-8, "LP cross-check")
        result.append(
            dict(
                fleet=path.stem,
                group=path.stem[0],
                split="new",
                method=m,
                bits=k,
                entries=len(menu),
                n=len(err),
                passed=int((err <= EPS + TOL).sum()),
                mean=err.mean(),
                max_error=err.max(),
                lp_gap=abs(err[i] - lp),
            )
        )
        raw[f"{m}_{k}_scores"] = err
        raw[f"{m}_{k}_codes"] = chosen
        raw[f"{m}_{k}_menu"] = menu
    np.savez_compressed(OUT / "budget" / path.name, **raw)
    return result


if __name__ == "__main__":
    (OUT / "budget").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows = [r for group in pool.map(one, sorted(OUT.glob("[AB]???.npz"))) for r in group]
    require(len(rows) == 360, "incomplete")
    with (OUT / "budget.csv").open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for tag in ["A", "B"]:
        for m in [A4C, PORTFOLIO]:
            for k in range(5):
                group = [
                    r
                    for r in rows
                    if r["split"] == "new"
                    and r["group"] == tag
                    and r["bits"] == k
                    and r["method"] == (m if k else TIME)
                ]
                require(len(group) == 20, "wrong count")
                print(
                    tag,
                    m,
                    k,
                    sum(r["passed"] for r in group),
                    np.mean([r["mean"] for r in group]) * 100,
                )
