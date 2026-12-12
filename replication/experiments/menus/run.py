"""Fit shared first actions without seeing the validation requests, then score them."""

import argparse, csv, json, os, platform, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import numpy as np
import scipy
from scipy import sparse as sp
from scipy.optimize import linprog
from common.benchmarks import (
    UNIT,
    HORIZON,
    WEIGHT_FAMILIES,
    BoundaryLP,
    make_depot,
    boundary_family,
    random_stream,
    weights,
)
from common.transport import Transport
from common.control import cross_values

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
EPS, TOL = 0.02, 1.0e-10


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def lp_data(tr, d, p0, P):
    """Variables a_i, one independent tail flow per profile, worst tolerance e."""
    L, H = P.shape
    N = len(d)
    D = sp.kron(sp.eye(L), tr.cols, format="csr")
    C = sp.kron(np.ones((L, 1)), tr.online[:, None], format="csr")
    A = sp.bmat(
        [
            [np.ones((1, N)), None, sp.csr_matrix((1, 1))],
            [sp.kron(np.ones((L, 1)), sp.eye(N)), sp.kron(sp.eye(L), tr.rows), None],
        ],
        format="csr",
    )
    b = np.r_[p0, np.tile(d, L)]
    G = sp.bmat([[sp.csr_matrix((L * H, N)), D, -C], [None, -D, -C]], format="csr")
    h = np.r_[P.ravel(), -P.ravel()]
    obj = np.r_[np.zeros(N + L * tr.size), 1.0]
    lo = np.r_[np.maximum(0, d - tr.caps * tr.ends), np.zeros(L * tr.size + 1)]
    hi = np.r_[np.minimum(tr.caps, d), np.tile(tr.caps[tr.row], L), 1.0]
    return obj, G, h, A, b, lo, hi


def lower_bound(data, y, u):
    # Any y and u <= 0 give a lower bound after minimizing the Lagrangian over the box.
    obj, G, h, A, b, lo, hi = data
    require(np.max(u) <= 0, "dual sign")
    z = obj - A.T @ y - G.T @ u
    return float(y @ b + u @ h + np.minimum(lo * z, hi * z).sum())


def score(tr, d, X, P):
    return cross_values(tr, np.maximum(0.0, d - np.atleast_2d(X)), P)


def fit(tr, d, p0, P, name, cert, log):
    data = lp_data(tr, d, p0, P)
    obj, G, h, A, b, lo, hi = data
    res = linprog(
        obj,
        G,
        h,
        A,
        b,
        bounds=np.column_stack([lo, hi]),
        method="highs-ipm",
        options={"ipm_optimality_tolerance": 1.0e-9},
    )
    require(res.success, (name, res.message))
    y, u = res.eqlin.marginals, np.minimum(res.ineqlin.marginals, 0.0)
    dual = lower_bound(data, y, u)
    x = res.x
    primal = max(np.abs(A @ x - b).max(), (G @ x - h).max(), (lo - x).max(), (x - hi).max())
    a = x[: len(d)].copy()
    check = score(tr, d, a, P).max()
    require(
        max(abs(dual - res.fun), abs(res.fun - check), primal) < 1.0e-7,
        (name, dual, res.fun, check, primal),
    )
    log.append(dict(name=name, count=len(P), lp=res.fun, dual=dual, dp=check, residual=primal))
    if name == "single":
        cert.update(eq_dual=y, ub_dual=u)
    return a


def calibration(tag, rep, f):
    samples, _ = boundary_family(f, tag, 100, rep, 50)
    plans, first = [np.stack([row[i] for row in samples]) for i in (1, 2)]
    return plans, first


def validation(tag, rep, f, plans):
    solver = BoundaryLP(f)
    rng = random_stream(tag, 100, rep, 20261212)
    seen = set(p.tobytes() for p in plans)
    test = []
    for k in range(450):
        family = WEIGHT_FAMILIES[k % len(WEIGHT_FAMILIES)]
        for retry in range(1500):
            w = weights(rng, HORIZON, family, retry)
            p, _ = solver.optimum(w)
            if p.tobytes() not in seen:
                seen.add(p.tobytes())
                test.append(p)
                break
        else:
            raise ArithmeticError("too few distinct test profiles")
    return np.array(test)


def run_one(job):
    tag, rep = job
    name = f"{tag}{rep:03d}"
    f = make_depot(tag, 100, rep)
    plans, first = calibration(tag, rep, f)
    H = int(f.ends.max())
    c, d, p0 = f.caps / UNIT, f.demands / UNIT, f.p0 / UNIT
    tr = Transport(c, f.ends, H)
    P = plans[:, 1 : H + 1] / UNIT
    cert = dict(c=c, d=d, ends=f.ends, p0=p0, train=plans, first=first)
    log = []
    one = fit(tr, d, p0, P, "single", cert, log)
    one_max, bound = log[0]["dp"], log[0]["dual"]
    X = one[None]
    steps = 0
    if one_max > EPS + TOL:
        require(bound > EPS + 1.0e-7, "insufficient margin for a lower bound")
        g = score(tr, d, first / UNIT, P)
        require(g.diagonal().max() < 1.0e-8, "infeasible generating witness")
        seeds = np.unravel_index(np.argmax(g + g.T), g.shape)
        cert["seeds"] = seeds
        split = g[seeds[0]] < g[seeds[1]]
        for steps in (1, 2):
            require(split.any() and not split.all(), "empty cluster")
            cert["split" + str(steps)] = split
            X = np.vstack(
                [
                    fit(tr, d, p0, P[ids], f"step{steps}_{j}", cert, log)
                    for j, ids in enumerate((split, ~split))
                ]
            )
            scores = score(tr, d, X, P)
            if scores.min(axis=0).max() <= EPS + TOL:
                break
            split = scores[0] < scores[1]
    fitted = np.vstack([one, X])
    xmax = score(tr, d, X, P).min(axis=0).max()
    require(np.max(np.abs(fitted.sum(axis=1) - p0)) < 1.0e-7, "first totals")
    require(
        np.all(fitted >= np.maximum(0.0, d - c * f.ends) - 1.0e-7)
        and np.all(fitted <= np.minimum(c, d) + 1.0e-7),
        "first bounds",
    )
    cert.update(single=one, menu=X)
    # No validation profiles have been generated at this point.
    test = validation(tag, rep, f, plans)
    all_p = np.vstack((plans, test))
    require(
        len(np.unique(all_p, axis=0)) == len(all_p)
        and np.all(all_p[:, 0] == f.p0)
        and np.all(all_p.sum(axis=1) == f.demands.sum()),
        "invalid or repeated profile",
    )
    cert["test"] = test
    row = dict(
        fleet=name,
        group=tag,
        split="new",
        n_test=len(test),
        single_max=one_max,
        lower=bound,
        entries=len(X),
        fit_rounds=steps,
        menu_max=xmax,
        covered=int(xmax <= EPS + TOL),
        max_lp_gap=max(abs(z["lp"] - z["dual"]) for z in log),
        max_primal=max(z["residual"] for z in log),
        max_score_gap=max(abs(z["lp"] - z["dp"]) for z in log),
    )
    if len(test):
        Z = test[:, 1 : H + 1] / UNIT
        E = score(tr, d, fitted, Z)
        cert["test_errors"] = E
        base, advised = E[0], E[1:].min(axis=0)
        pass1, pass2 = base <= EPS + TOL, advised <= EPS + TOL
        oracle = int((E[1:] <= EPS + TOL).sum(axis=1).max())
        lp_diffs = []
        for x, e in zip(fitted, E):
            for i in set([0, int(np.abs(e - EPS).argmin()), int(e.argmax())]):
                check = tr.direct_minimax(np.maximum(0.0, d - x), Z[i])
                lp_diffs.append(abs(e[i] - check))
        require(max(lp_diffs) < 1.0e-7, "transportation check")
        row.update(
            single_pass=int(pass1.sum()),
            fixed_member_pass=oracle,
            menu_pass=int(pass2.sum()),
            gained=int((pass2 & ~pass1).sum()),
            lost=int((pass1 & ~pass2).sum()),
            single_mean=base.mean(),
            menu_mean=advised.mean(),
            single_worst=base.max(),
            menu_worst=advised.max(),
            score_checks=len(lp_diffs),
            max_direct_gap=max(lp_diffs),
        )
    np.savez_compressed(OUT / (name + ".npz"), **cert)
    (OUT / (name + ".json")).write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(
        name,
        len(X),
        round(one_max * 100, 4),
        round(xmax * 100, 4),
        row.get("single_pass"),
        row.get("menu_pass"),
        flush=True,
    )
    return row


def summarize(rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / "fleets.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = {
        "python": platform.python_version(),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
    }
    for split in ("new",):
        for cohort in ("A", "B", "AB"):
            sub = [r for r in rows if r["split"] == split and r["group"] in cohort]
            if not sub:
                continue
            n_one = sum(int(r["entries"] == 1) for r in sub)
            a = dict(
                fleets=len(sub),
                one=n_one,
                two=sum(r["covered"] for r in sub) - n_one,
                unresolved=sum(1 - r["covered"] for r in sub),
            )
            ext = [r for r in sub if r["n_test"]]
            if ext:
                a.update(
                    {
                        k: sum(r[k] for r in ext)
                        for k in (
                            "n_test",
                            "single_pass",
                            "fixed_member_pass",
                            "menu_pass",
                            "gained",
                            "lost",
                            "score_checks",
                        )
                    }
                )
                a.update({k: np.mean([r[k] for r in ext]) for k in ("single_mean", "menu_mean")})
                a["max_direct_gap"] = max(r["max_direct_gap"] for r in ext)
                if split == "new":
                    deltas = np.array(
                        [(r["menu_pass"] - r["single_pass"]) / r["n_test"] for r in ext]
                    )
                    a.update(
                        improved=int(sum(deltas > 0)),
                        unchanged=int(sum(deltas == 0)),
                        worse=int(sum(deltas < 0)),
                    )
                    rng = np.random.default_rng(20261212)
                    draws = np.zeros(20000)
                    for key in cohort:
                        z = deltas[[r["group"] == key for r in ext]]
                        if len(z):
                            draws += rng.choice(z, (20000, len(z)), replace=True).sum(axis=1) / len(
                                deltas
                            )
                    a["ci"] = np.percentile(draws, [2.5, 97.5]).tolist()
            summary[split + "_" + cohort] = a
    print(json.dumps(summary, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def use_dir(path):
    global OUT
    OUT = path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    OUT = args.out.resolve()
    if args.smoke:
        OUT = OUT / "smoke"
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = [(t, r) for r in range(100, 120) for t in "AB"]
    if args.smoke:
        jobs = [("A", 100), ("B", 100)]
    with ProcessPoolExecutor(args.workers, initializer=use_dir, initargs=(OUT,)) as pool:
        rows = list(pool.map(run_one, jobs))
    summarize(rows)
