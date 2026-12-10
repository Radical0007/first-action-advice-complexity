"""Shared single-step, rolling, and metrics code for the round-2 protocols."""
from time import perf_counter

import numpy as np

from common.control import BASELINES, action_error, baseline, box, cross_values, values
from common.io import require
from common.statistics import rates
from common.transport import Transport

from .anchored import (A4C, ALL_EDF, MENU_METHODS, PHYSICAL_TOL, PURE_METHODS, RANDOM, TIE_TOL,
                       build_anchored_menu, build_pure_menu, select_anchored_code)


SINGLE = [(m, 0) for m in BASELINES] + [(m, b) for m in MENU_METHODS for b in range(1, 5)] + [
    ("Offline-Oracle", None)]
D_METHODS = ([(m, 0) for m in ("EDF", "LDF", "LLF")] +
             [(m, b) for m in PURE_METHODS + MENU_METHODS[:3] for b in range(1, 4)])
REAL_SINGLE = [(m, 0) for m in BASELINES] + [(A4C, b) for b in range(1, 4)]
REAL_ROLL = REAL_SINGLE[:]
ROLL = REAL_ROLL + [(ALL_EDF, 3), (RANDOM, 3)]


def selector(candidates, scores):
    return np.array([select_anchored_code(candidates, score, candidates[0])[0]
                     for score in scores.T], dtype=np.int16)


def single(caps, ends, demand, targets, methods, seed):
    total = float(targets[0, 0])
    require(np.max(np.abs(targets[:, 0] - total), initial=0) < PHYSICAL_TOL, "single public total")
    transport = Transport(caps, ends, targets.shape[1] - 1)
    lo, hi = box(caps, ends, demand)
    err, codes, timings, menus = {}, {}, {}, {}
    residual_max, cross_gap, checks = 0., 0., 0
    state_rng = np.random.default_rng(seed)
    for group in dict.fromkeys(m for m, _ in methods):
        budgets = [b for m, b in methods if m == group]
        if group == "Offline-Oracle":
            err[group, None] = np.zeros(len(targets))
            codes[group, None] = np.full(len(targets), -1, dtype=np.int16)
            timings[group, None] = (None, None)
            continue
        seed_group = int(state_rng.integers(2**32))
        tables = []
        for b in budgets:
            start = perf_counter()
            if b == 0:
                table = baseline(group, caps, ends, demand, total)[None]
            elif group in PURE_METHODS:
                table = build_pure_menu(group, caps, ends, demand, total, b)
            else:
                table = build_anchored_menu(group, caps, ends, demand, total, b, np.random.default_rng(seed_group))
            timings[group, b] = (1000 * (perf_counter() - start), len(table))
            residual_max = max(residual_max, action_error(table, total, lo, hi))
            menus[group, b] = table
            tables.append(table)
        distinct, pos = np.unique(np.vstack(tables), axis=0, return_inverse=True)
        remaining = np.maximum(0., demand - distinct)
        score = cross_values(transport, remaining, targets[:, 1:])
        index = int(state_rng.integers(len(targets)))
        code = int(state_rng.integers(len(remaining)))
        direct = transport.direct_minimax(remaining[code], targets[index, 1:])
        cross_gap = max(cross_gap, abs(float(score[code, index]) - direct))
        checks += 1
        i = 0
        for b, t in zip(budgets, tables, strict=True):
            values_k = score[pos[i:i + len(t)]]
            selected = selector(t, values_k) if (b and group in MENU_METHODS) else values_k.argmin(axis=0)
            err[group, b] = values_k[selected, np.arange(len(selected))]
            codes[group, b] = selected
            i += len(t)
    llf = err["LLF", 0]
    anchor = menus["LLF", 0][0]
    n_checked = 0
    worst_gain_deficit = 0.
    for key in methods:
        if key[0] in MENU_METHODS:
            require(np.array_equal(menus[key][0], anchor), ("invalid shared LLF anchor", key))
            difference = float(np.max(err[key] - llf, initial=0.))
            require(difference <= 1e-12, ("pointwise LLF dominance violated", key, difference))
            worst_gain_deficit = max(worst_gain_deficit, difference)
            n_checked += len(llf)
    require(residual_max < PHYSICAL_TOL and cross_gap < 1e-9, "single step LP or physical residual")
    return {
        "errors": np.stack([err[key] for key in methods]),
        "codes": np.stack([codes[key] for key in methods]).astype(np.int16),
    }, {
        "menu_build_ms": [timings[key][0] for key in methods],
        "menu_sizes": [timings[key][1] for key in methods],
        "anchor_comparisons": n_checked, "anchor_max_deficit": worst_gain_deficit,
        "max_first_residual": residual_max, "minimax_crosschecks": checks, "max_minimax_gap": cross_gap,
    }


def static_rollout(caps, ends, demand, targets, methods, seed, slot_hours=1.):
    horizon = targets.shape[1] - 1
    count, n = len(targets), len(caps)
    rest = np.broadcast_to(demand, (len(methods), count, n)).copy()
    plans = np.zeros((len(methods), count, horizon + 1, n))
    codes = np.zeros((len(methods), count, horizon + 1), dtype=np.int16)
    total_codes = np.zeros(len(methods), dtype=np.int64)
    elapsed = np.zeros(len(methods))
    worst = 0.
    score_calls = 0
    rng = np.random.default_rng(seed)
    for t in range(horizon + 1):
        live = ends >= t
        if not live.any():
            continue
        cap, remaining = caps[live], ends[live] - t
        transport = Transport(cap, remaining, horizon - t)
        for k, (method, bits) in enumerate(methods):
            started = perf_counter()
            d = rest[k][:, live]
            lo, hi = box(cap, remaining, d)
            p = np.clip(targets[:, t], lo.sum(axis=1), hi.sum(axis=1))
            if bits == 0:
                a = np.stack([baseline(method, cap, remaining, r, q, (l, h))
                              for r, q, l, h in zip(d, p, lo, hi, strict=True)])
            else:
                menus = [build_anchored_menu(method, cap, remaining, r, q, bits, rng, (l, h))
                         for r, q, l, h in zip(d, p, lo, hi, strict=True)]
                sizes = np.array([len(x) for x in menus])
                total_codes[k] += sizes.sum()
                a = np.stack([m[0] for m in menus])
                need = np.flatnonzero(sizes > 1)
                if len(need) and t < horizon:
                    anchors = values(transport, np.maximum(0., d[need] - a[need]), targets[need, t + 1:])
                    score_calls += len(need)
                    improve = anchors > TIE_TOL
                    remain = need[improve]
                    if len(remain):
                        more = sizes[remain] - 1
                        concat = np.vstack([menus[i][1:] for i in remain])
                        owner = np.repeat(remain, more)
                        other = values(transport, np.maximum(0., d[owner] - concat), targets[owner, t + 1:])
                        score_calls += len(owner)
                        start = 0
                        for i, anchor_score, length in zip(remain, anchors[improve], more, strict=True):
                            selected, _ = select_anchored_code(menus[i],
                                    np.r_[anchor_score, other[start:start + length]], menus[i][0])
                            a[i] = menus[i][selected]
                            codes[k, i, t] = selected
                            start += length
            worst = max(worst, action_error(a, p, lo, hi))
            rest[k][:, live] = np.maximum(0., d - a)
            plans[k, :, t][:, live] = a
            elapsed[k] += perf_counter() - started
    cap_matrix = (ends[None] >= np.arange(horizon + 1)[:, None]) * caps
    online = cap_matrix.sum(axis=1)
    active_count = int(np.count_nonzero(online))
    meta = {
        "sub_capacity_kw": caps.sum() / slot_hours, "opening_capacity_kw": online[0] / slot_hours,
        "elapsed_s": elapsed.tolist(), "active_slots": active_count,
        "menu_sizes_mean": (total_codes / (count * active_count)).tolist(), "target_count": count,
        "max_current_residual": worst, "rank_minimax_checks": score_calls,
    }
    return rollout_record(plans, codes, cap_matrix, demand, targets, slot_hours, meta)


def dynamic_rollout(capacity, demand, target, caps, methods, site_capacity_kw, window_solver, slot_hours=.5):
    """Replay variable-capacity arrival windows with a current-state-only decoder."""
    n, width = capacity.shape
    rest = np.broadcast_to(demand, (len(methods), n)).copy()
    plans = np.zeros((len(methods), 1, width, n))
    codes = np.zeros((len(methods), 1, width), dtype=np.int16)
    final = width - 1 - (capacity > 0)[:, ::-1].argmax(axis=1)
    elapsed = np.zeros(len(methods))
    entries = np.zeros(len(methods), dtype=np.int64)
    worst, lp_checks = 0., 0
    online = capacity.sum(axis=0)
    for t in range(width):
        live = capacity[:, t] > 0.
        if not live.any():
            continue
        tail = window_solver(capacity[:, t + 1:])
        future_cap = capacity[live, t + 1:].sum(axis=1)
        live_cap = capacity[live, t]
        current_cap, ends = caps[live], final[live] - t
        for k, (method, bits) in enumerate(methods):
            start = perf_counter()
            d = rest[k, live]
            hi = np.minimum(live_cap, d)
            lo = np.minimum(hi, np.maximum(0., d - future_cap))
            p = float(np.clip(target[t], lo.sum(), hi.sum()))
            if bits == 0:
                a = baseline(method, current_cap, ends, d, p, (lo, hi))
            else:
                menu = build_anchored_menu(method, current_cap, ends, d, p, bits, bounds=(lo, hi))
                entries[k] += len(menu)
                a = menu[0]
                if t < width - 1 and len(menu) > 1:
                    r = rest[k].copy()
                    r[live] = np.maximum(0., d - a)
                    anchor_score = tail.minimax(r, target[t + 1:])
                    lp_checks += 1
                    if anchor_score > TIE_TOL:
                        score = [anchor_score]
                        for other in menu[1:]:
                            r[live] = np.maximum(0., d - other)
                            score.append(tail.minimax(r, target[t + 1:]))
                            lp_checks += 1
                        code, _ = select_anchored_code(menu, score, a)
                        a = menu[code]
                        codes[k, 0, t] = code
            worst = max(worst, action_error(a, p, lo, hi))
            rest[k, live] = np.maximum(0., d - a)
            plans[k, 0, t, live] = a
            elapsed[k] += perf_counter() - start
    active_count = int(np.count_nonzero(online))
    meta = {
        "sub_capacity_kw": site_capacity_kw, "opening_capacity_kw": online[0] / slot_hours,
        "elapsed_s": elapsed.tolist(), "active_slots": active_count,
        "menu_sizes_mean": (entries / active_count).tolist(), "target_count": 1,
        "max_current_residual": worst, "window_minimax_lp_checks": lp_checks,
    }
    return rollout_record(plans, codes, capacity.T, demand, target[None], slot_hours, meta)


def rollout_record(plans, codes, capacity, demand, targets, slot_hours, meta):
    """Validate full delivery and save the primitives underlying both metric families."""
    residual = float(np.max(np.abs(plans.sum(axis=-2) - demand), initial=0.))
    violation = float(max(np.max(-plans, initial=0.), np.max(plans - capacity, initial=0.),
                         meta["max_current_residual"]))
    require(max(residual, violation) < PHYSICAL_TOL,
            ("rollout physical residual", residual, violation))
    online = capacity.sum(axis=1) / slot_hours
    deviations = np.abs(plans.sum(axis=-1) - targets) / slot_hours
    meta.update({"max_delivery_residual": residual, "max_physical_residual": violation,
                 "full_delivery": int(plans.shape[0] * plans.shape[1]), "slot_hours": slot_hours})
    return {"plans": plans, "codes": codes, "deviation_kw": deviations, "online_kw": online,
            "target": targets, "capacity": capacity, "demand": demand}, meta


def metric_arrays(data, meta):
    kw = data["deviation_kw"]
    online = data["online_kw"]
    active = online > 0.
    c0 = meta["sub_capacity_kw"]
    rel = np.divide(kw, online, out=np.zeros_like(kw), where=active)
    sub = kw / c0
    opening = meta["opening_capacity_kw"]
    opening_peak = kw.max(axis=-1) / opening if opening > 0 else np.full(kw.shape[:-1], np.nan)
    return {
        "peak_online": rel.max(axis=-1), "peak_sub": sub.max(axis=-1), "peak_kw": kw.max(axis=-1),
        "rmse_online": np.sqrt((rel[..., active]**2).mean(axis=-1)),
        "rmse_sub": np.sqrt((sub[..., active]**2).mean(axis=-1)),
        "peak_opening_C0": opening_peak,
        "interventions": np.count_nonzero(data["codes"][..., active], axis=-1),
    }


def pack_rollout(data, meta):
    return {**data, **metric_arrays(data, meta)}


def describe_one(cases, methods, identifiers):
    """Cases are pairs (metrics arrays, run manifest)."""
    table = []
    errors = np.concatenate([a["errors"] for a, _ in cases], axis=1)
    codes = np.concatenate([a["codes"] for a, _ in cases], axis=1)
    for k, (method, bits) in enumerate(methods):
        estimates = rates(errors[k])
        time = [meta["menu_build_ms"][k] for a, meta in cases]
        sizes = [meta["menu_sizes"][k] for a, meta in cases]
        table.append({**identifiers, "method": method, "bits": bits, "cases": len(cases),
                      "scenarios": errors.shape[1], **estimates,
                      "intervention_rate": float(np.mean(codes[k] > 0)) if method in MENU_METHODS else 0.,
                      "mean_build_ms": None if bits is None else float(np.mean(time)),
                      "mean_menu_size": None if bits is None else float(np.mean(sizes)),
                      "cases_with_full_budget": None if bits is None else sum(size == 2**bits for size in sizes)})
    return table


def describe_roll(cases, methods, identifiers):
    keys = ("peak_online", "peak_sub", "peak_kw", "rmse_online", "rmse_sub", "peak_opening_C0", "interventions")
    all_values = {key: np.concatenate([a[key] for a, _ in cases], axis=1) for key in keys}
    slot_calls = sum(meta["active_slots"] * meta["target_count"] for a, meta in cases)
    rows = []
    for i, (method, bits) in enumerate(methods):
        row = {**identifiers, "method": method, "bits": bits, "cases": len(cases),
               "scenarios": all_values["peak_kw"].shape[1], "active_slot_calls": slot_calls}
        for key in keys[:3]:
            scores = all_values[key][i]
            row.update({f"{key}_mean": float(scores.mean()), f"{key}_p95": float(np.quantile(scores, .95)),
                        f"{key}_max": float(scores.max())})
        opening = all_values["peak_opening_C0"][i]
        row["peak_opening_C0_mean"] = None if np.isnan(opening).all() else float(np.nanmean(opening))
        row.update({
            "rmse_online_mean": float(all_values["rmse_online"][i].mean()),
            "rmse_sub_mean": float(all_values["rmse_sub"][i].mean()),
            "within_online_2pct": float(np.mean(all_values["peak_online"][i] <= .02 + 1e-12)),
            "within_sub_2pct": float(np.mean(all_values["peak_sub"][i] <= .02 + 1e-12)),
            "within_sub_5pct": float(np.mean(all_values["peak_sub"][i] <= .05 + 1e-12)),
            "intervention_rate": float(all_values["interventions"][i].sum() / slot_calls),
            "mean_slot_ms": 1000 * sum(meta["elapsed_s"][i] for a, meta in cases) / slot_calls,
            "full_delivery": row["scenarios"], "delivery_residual_max": max(meta["max_delivery_residual"]
                                                                            for a, meta in cases),
            "mean_sub_capacity_kw": float(np.mean([meta["sub_capacity_kw"] for a, meta in cases])),
        })
        rows.append(row)
    return rows


ROLL_FIELDS = ("peak_online", "peak_sub", "peak_kw", "rmse_online", "rmse_sub",
               "peak_opening_C0", "interventions")
