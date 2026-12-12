"""Recompute the workday experiment from the processed JPL and OPSD inputs."""

import argparse
import csv
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
import numpy as np
from common.io import read_json, require
from fleet_and_dispatch.exp5b_anchored_controller.anchored import PHYSICAL_TOL
from fleet_and_dispatch.round3.menus import A4C, ENERGY, PORTFOLIO, dispatch
from fleet_and_dispatch.round3.protocol import dynamic
from real_trace_replay.exp6_real_trace.inputs import CAP_KW
from real_trace_replay.exp6_real_trace.window import WindowLP
from real_trace_replay.exp6b_congested_real_trace.run import REGIMES, transformed

METHODS = [(ENERGY, 0, "causal"), (A4C, 3, ENERGY), (PORTFOLIO, 3, ENERGY)]
KEYS = ("llf", "a4c", "portfolio", "first")
DT = 0.5


def run_case(source, index, regime):
    name = f"dynamic{index:02d}"
    info = read_json(source / (name + ".json"))
    meta = info["meta"]
    with np.load(source / (name + ".npz"), allow_pickle=False) as raw:
        cap0 = raw["capacity_kwh"]
        d, stress = transformed(raw["demand_kwh"], cap0.sum(axis=1), regime)
        factor = stress["power_derating"]
        cap = cap0 * factor
        target, witness, _, _, residual = WindowLP(cap).project(d, raw["measured_grid_shape"])
    require(np.max(abs(witness.sum(axis=1) - d)) < 1e-8, "reference delivery")
    require(np.max(abs(witness.sum(axis=0) - target)) < 1e-8, "reference tracking")
    require(np.max(abs(witness - np.clip(witness, 0, cap))) < 1e-8, "reference box")
    site = 52 * CAP_KW * factor
    ratings = np.full(len(d), CAP_KW * DT * factor)
    out, _ = dynamic(cap, d, target, ratings, METHODS, site, slot_hours=DT)
    n, width = cap.shape
    last = width - 1 - np.argmax(cap[:, ::-1] > 0, axis=1)
    plans = np.zeros((4, width, n))
    plans[:3] = out["plans"][:, 0]
    rest = np.tile(d, (4, 1))
    switched = False
    for t in range(width):
        live = cap[:, t] > 0
        future = cap[:, t + 1 :].sum(axis=1)
        code = int(out["codes"][1, 0, t])
        require(0 <= code < 8, "index")
        take = bool(code) and not switched
        row = dict(
            regime=regime,
            date=meta["day"],
            grid_date=info["grid_date"],
            sessions=n,
            midday_arrivals=meta["midday_arrivals"],
            clipped_sessions=stress["clipped_sessions"],
            slot=t,
            time_local=f"{7 + t // 2:02d}:{30 * (t % 2):02d}",
            target_kw=target[t] / DT,
            site_kw=site,
            online_kw=cap[live, t].sum() / DT,
            live_sessions=int(live.sum()),
            a4c_code=code,
            apply_first=int(take),
        )
        if not switched:
            require(np.max(abs(rest[1] - rest[3])) < 1e-9, "state before first switch")
        for k, key in enumerate(KEYS):
            r = rest[k, live]
            hi = np.minimum(cap[live, t], r)
            lo = np.minimum(hi, np.maximum(0.0, r - future[live]))
            request = np.clip(target[t], lo.sum(), hi.sum())
            default = (
                dispatch(ENERGY, ratings[live], last[live] - t, r, request, (lo, hi))
                if live.any()
                else np.empty(0)
            )
            if k == 1:
                moved = np.max(abs(plans[k, t, live] - default), initial=0.0) > PHYSICAL_TOL
                require(bool(code) == moved, "switch vs own default")
            if k == 3:
                plans[k, t, live] = plans[1, t, live] if take else default
            x = plans[k, t]
            require(np.max(abs(x - np.clip(x, 0, cap[:, t]))) < 1e-9, "power box")
            require(abs(x.sum() - request) < 1e-9, "clipped total")
            row[key + "_finished"] = int((r < 1e-9).sum())
            row[key + "_lo_kw"], row[key + "_hi_kw"] = lo.sum() / DT, hi.sum() / DT
            row[key + "_kw"] = x.sum() / DT
            rest[k] = np.maximum(0.0, rest[k] - x)
            require(np.max(rest[k] - future) < 1e-9, "individual completion")
        switched |= take
        yield row
    require(np.max(abs(plans.sum(axis=1) - d)) < 1e-8, "energy delivery")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO / "runs/exp6_real_trace/raw")
    parser.add_argument("--out", type=Path, default=REPO / "runs/first_dispatch/slots.csv")
    args = parser.parse_args()
    rows = []
    for regime in REGIMES:
        for idx in range(20):
            rows.extend(run_case(args.source, idx, regime))
        print(regime, "20 dates checked", flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
