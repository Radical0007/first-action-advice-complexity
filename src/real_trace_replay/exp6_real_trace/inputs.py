"""Parse immutable ACN and OPSD downloads; sample only actual dated observations."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
import gzip
import json
from pathlib import Path

import numpy as np

from common.io import ROOT, digest, read_json, require, write_json


DATA = ROOT / "data"
CAP_KW = 208 * 32 / 1000
SLOT = 1800
PDT = timezone(timedelta(hours=-7))
CEST = timezone(timedelta(hours=2))
GRID_FIELDS = ("DE_load_actual_entsoe_transparency", "DE_wind_generation_actual",
               "DE_solar_generation_actual")
HARDWARE_RECORD = "jpl_hardware_receipt.json"
SOURCE_STATUS = {
    "ev": "https://ev.caltech.edu/dataset",
    "grid": "https://doi.org/10.25832/time_series/2020-10-06",
    "jpl_evse_configuration": "https://github.com/zach401/acnportal/blob/5a2373dbab480f56383e4ecf2d118c72c8430df1/acnportal/acnsim/network/sites/jpl_acn.py",
    "AeroVironment_nameplate": "https://github.com/zach401/acnportal/blob/5a2373dbab480f56383e4ecf2d118c72c8430df1/acnportal/acnsim/models/evse.py",
}


@dataclass
class Session:
    ident: str
    station: str
    start: int
    end: int
    meter: float
    times: np.ndarray
    energy: np.ndarray
    raw_energy: np.ndarray
    sample_cap: float

    def between(self, a, b, raw=False):
        series = self.raw_energy if raw else self.energy
        return float(np.interp(b, self.times, series) - np.interp(a, self.times, series))


def rfc_seconds(times):
    """Parse the fixed RFC1123 timestamp schema without per-sample datetime construction."""
    samples = np.asarray(times, dtype="S29").view(np.uint8).reshape(-1, 29)
    hhmmss = samples[:, [17, 18, 20, 21, 23, 24]].astype(np.int64) - 48
    require(np.all((hhmmss >= 0) & (hhmmss <= 9)), "malformed current timestamp")
    ymd = np.ascontiguousarray(samples[:, 5:16]).view("S11").ravel()
    days, inverse = np.unique(ymd, return_inverse=True)
    base = [int(datetime.strptime(x.decode("ascii"), "%d %b %Y").replace(tzinfo=timezone.utc).timestamp())
            for x in days]
    return np.asarray(base)[inverse] + hhmmss @ np.array([36000, 3600, 600, 60, 10, 1])


def empty_series(start, end):
    return np.array([start, end]), np.zeros(2), np.zeros(2)


def current_energy(record, start, end, meter):
    current = record.get("chargingCurrent") or {}
    timestamps = current.get("timestamps") or []
    amps = current.get("current") or []
    require(len(amps) == len(timestamps), "current pairs")
    if not timestamps or meter <= 0:
        require(meter == 0, "missing positive-energy current trace")
        return (*empty_series(start, end), 0, 0., 1., 0.)
    t = rfc_seconds(timestamps)
    a = np.array(amps, dtype=float)
    valid = np.isfinite(a)
    t, a = t[valid], a[valid]
    require(len(t) >= 2, "too few measured current samples")
    if np.any(np.diff(t) < 0):
        ix = np.argsort(t, kind="stable")
        t, a = t[ix], a[ix]
    ends = np.r_[t[1:], end]
    left = np.maximum(t, start)
    right = np.minimum(np.minimum(ends, end), t + 60)
    select = left < right
    left, right, a = left[select], right[select], a[select]
    covered = (right - left).sum()
    require(covered >= .85 * (end - start), "current sample coverage below 85%")
    samples_clipped = int(np.count_nonzero((a < 0) | (a > 32)))
    clipped = np.clip(a, 0, 32)
    energies = clipped * 208 / 1000 / 3600 * (right - left)
    cum = np.cumsum(energies)
    require(len(cum) and cum[-1] > 1e-6, "positive meter energy without measured current")
    calibration = meter / cum[-1]
    require(.65 <= calibration <= 1.60, "meter/current integration ratio outside [0.65, 1.60]")
    times = np.r_[start, np.column_stack((left, right)).ravel(), end]
    raw_cumulative = np.r_[0., np.column_stack((cum - energies, cum)).ravel(), cum[-1]]
    scaled = raw_cumulative * calibration
    return times, scaled, raw_cumulative, samples_clipped, float(cum[-1]), float(calibration), float(covered)


def checked_receipts():
    ev_files = [r for p in sorted((DATA / "acn_jpl").glob("*.receipt.json")) for r in read_json(p)]
    grid = read_json(DATA / "opsd_receipt.json")
    hardware = read_json(DATA / HARDWARE_RECORD) if (DATA / HARDWARE_RECORD).exists() else None
    require(ev_files and grid, "ACN/OPSD downloads are required")
    for receipt in ev_files + [grid] + ([hardware] if hardware else []):
        path = DATA / receipt["file"]
        require(path.stat().st_size == receipt["bytes"] and digest(path) == receipt["sha256"],
                ("downloaded file hash mismatch", receipt["file"]))
    return ev_files, grid, hardware


def load_ev(receipts):
    seen = set()
    ok = []
    invalid = []
    counts = Counter()
    outliers = Counter()
    calibration = []
    for receipt in receipts:
        with gzip.open(DATA / receipt["file"], "rt", encoding="utf-8") as stream:
            rows = json.load(stream)["_items"]
        require(len(rows) == receipt["raw_rows"], "ACN API row receipt mismatch")
        counts["raw_session_rows"] += len(rows)
        for row in rows:
            start = end = None
            try:
                ident = row["sessionID"]
                if ident in seen:
                    counts["duplicate_rows"] += 1
                    continue
                seen.add(ident)
                start = int(parsedate_to_datetime(row["connectionTime"]).timestamp())
                end = int(parsedate_to_datetime(row["disconnectTime"]).timestamp())
                meter = float(row["kWhDelivered"])
                require(np.isfinite(meter) and meter >= 0 and end > start and end - start <= 72 * 3600,
                        "bad duration or total metered energy")
                ts, kwh, raw, clipped, estimated, factor, covered = current_energy(row, start, end, meter)
                ok.append(Session(ident, row["stationID"], start, end, meter, ts, kwh, raw, CAP_KW))
                counts["usable_session_rows"] += 1
                counts["zero_meter_sessions_retained"] += meter == 0
                counts["current_samples_clipped_to_nameplate"] += clipped
                counts["sessions_with_current_clips"] += clipped > 0
                if meter > 0:
                    calibration.append(factor)
            except (KeyError, TypeError, ValueError, ArithmeticError) as problem:
                outliers[str(problem)] += 1
                invalid.append((start, end))
                counts["removed_session_rows"] += 1
    return sorted(ok, key=lambda r: (r.start, r.ident)), invalid, {
        **counts, "dropped_by_reason": dict(outliers),
        "meter_to_nominal_integral_factor": [float(np.min(calibration)), float(np.median(calibration)),
                                             float(np.max(calibration))],
    }


def grid_days(path, raw_expected):
    bins = defaultdict(dict)
    rows = missing = negative = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        columns = [header.index(k) for k in GRID_FIELDS]
        time_column = header.index("utc_timestamp")
        for row in reader:
            rows += 1
            dt = datetime.fromisoformat(row[time_column].replace("Z", "+00:00")).astimezone(CEST)
            if not date(2019, 5, 1) <= dt.date() < date(2019, 10, 20):
                continue
            try:
                values = [float(row[i]) for i in columns]
                require(all(np.isfinite(values)), "nonfinite grid observation")
            except ValueError:
                missing += 1
                continue
            net = values[0] - values[1] - values[2]
            if net <= 0:
                negative += 1
                continue
            quarter = dt.hour * 4 + dt.minute // 15
            require(quarter not in bins[dt.date()], "duplicate grid timestamp")
            bins[dt.date()][quarter] = net
    require(rows == raw_expected, "OPSD CSV raw row denominator")
    complete = {day: np.array([values[j] for j in range(96)]).reshape(48, 2).mean(axis=1)
                for day, values in bins.items() if len(values) == 96}
    workdays = sorted(day for day in complete if day.weekday() < 5)
    require(len(workdays) >= 60, "need 60 complete observed grid workdays")
    take = np.linspace(0, len(workdays) - 1, 60).round().astype(int)
    selected = [(workdays[i], complete[workdays[i]]) for i in take]
    return selected, {"raw_grid_rows": rows, "missing_grid_rows_in_window": missing,
                      "nonpositive_net_load_rows_in_window": negative,
                      "incomplete_grid_days_in_window": len(bins) - len(complete),
                      "complete_days": len(complete), "selected_workdays": [day.isoformat() for day, _ in selected],
                      "scope": "German DE aggregate observed load minus wind and solar; independent shape replay"}


def timestamp(day, hour=0, minute=0):
    return int(datetime.combine(day, time(hour, minute), PDT).timestamp())


def dates_between(sessions):
    lo = datetime.fromtimestamp(sessions[0].start, PDT).date()
    hi = max(datetime.fromtimestamp(session.start, PDT).date() for session in sessions)
    return [lo + timedelta(days=day) for day in range((hi - lo).days + 1)
            if (lo + timedelta(days=day)).weekday() < 5]


def choose_snapshots(sessions, invalid, count=30):
    pool, stats = [], Counter()
    dates = dates_between(sessions)
    for day in dates:
        choices = []
        for hr, mn in ((9, 0), (9, 30), (10, 0), (10, 30), (11, 0)):
            now = timestamp(day, hr, mn)
            if any(a is not None and b is not None and a <= now < b for a, b in invalid):
                stats["snapshot_candidates_with_invalid_active_session"] += 1
            active = [s for s in sessions if s.start <= now < s.end]
            if not 15 <= len(active) <= 60:
                stats["snapshot_candidates_outside_n_range"] += 1
                continue
            capacity = np.array([s.sample_cap / 2 for s in active])
            stop = np.clip([(s.end - now) // SLOT for s in active], 1, 24)
            raw_demands = np.array([s.between(now, s.end) for s in active])
            demands = np.minimum(raw_demands, (stop + 1) * capacity)
            metered_first = float(sum(s.between(now, now + SLOT, raw=True) for s in active))
            lower = np.maximum(0., demands - stop * capacity).sum()
            upper = np.minimum(demands, capacity).sum()
            physical_first = float(np.clip(metered_first, lower, upper))
            grid_index = 2 * hr + mn // 30
            meta = {"day": str(day), "local_time": f"{hr:02d}:{mn:02d}", "timestamp_utc_s": now,
                    "session_ids": [s.ident for s in active], "n": len(active), "grid_start": grid_index,
                    "raw_p0_kwh": metered_first, "p0_kwh": physical_first,
                    "demand_clipped_sessions": int(np.count_nonzero(raw_demands > demands + 1e-10)),
                    "demand_clipped_kwh": float((raw_demands - demands).sum()),
                    "raw_remaining_kwh": float(raw_demands.sum()),
                    "deadline_horizon_truncated_sessions": sum(s.end >= now + 25 * SLOT for s in active),
                    "terminal_rounding_to_min_one_slot": sum(s.end < now + SLOT for s in active),
                    "invalid_active_sessions_filtered": sum(a is not None and b is not None and a <= now < b
                                                            for a, b in invalid)}
            # Count genuine connected sessions; do not rank by eventual tracking results.
            choices.append((capacity, demands, stop, physical_first, meta))
        if choices:
            pool.append(max(choices, key=lambda r: (r[-1]["n"], -r[-1]["grid_start"])))
    require(len(pool) >= count, ("insufficient dated JPL snapshots", len(pool)))
    chosen = pool[:count]
    stats["available_eligible_workdays"] = len(pool)
    stats["selected_snapshots"] = len(chosen)
    stats["sampled_vehicle_slots_demand_clipped"] = sum(x[-1]["demand_clipped_sessions"] for x in chosen)
    stats["sampled_snapshot_initial_total_projected"] = sum(abs(x[-1]["p0_kwh"] - x[-1]["raw_p0_kwh"]) > 1e-10
                                                           for x in chosen)
    return chosen, dict(stats)


def choose_dynamic(sessions, invalid, count=20):
    pool = []
    for day in dates_between(sessions):
        start = timestamp(day, 7)
        finish = start + 28 * SLOT
        if any(a is not None and b is not None and a < finish and b > start for a, b in invalid):
            continue
        today = [s for s in sessions if s.start < finish and s.end > start]
        if len(today) < 20:
            continue
        clocks = start + SLOT * np.arange(28)
        caps = np.stack([np.maximum(0., np.minimum(s.end, clocks + SLOT) - np.maximum(s.start, clocks))
                         * s.sample_cap / 3600 for s in today])
        registered = np.array([s.between(start, finish) for s in today])
        demand = np.minimum(registered, caps.sum(axis=1))
        meta = {"day": str(day), "start_utc_s": start, "sessions": len(today),
                "session_ids": [s.ident for s in today], "connect_utc_s": [s.start for s in today],
                "disconnect_utc_s": [s.end for s in today],
                "midday_arrivals": sum(start < s.start < finish for s in today),
                "midday_departures": sum(start < s.end < finish for s in today),
                "clipped_sessions": int(np.count_nonzero(registered > demand + 1e-10)),
                "clipped_energy_kwh": float((registered - demand).sum())}
        pool.append((caps, demand, meta))
    require(len(pool) >= count, ("insufficient fully observed dynamic days", len(pool)))
    # Prefer days that can retain every measured kWh within physical overlap caps.
    intact = [case for case in pool if case[-1]["clipped_sessions"] == 0]
    return (intact + [case for case in pool if case[-1]["clipped_sessions"] > 0])[:count]


def inputs(count_snapshots=30, count_dynamic=20):
    ev_files, grid, hardware = checked_receipts()
    sessions, invalid, ev_stats = load_ev(ev_files)
    shapes, grid_stats = grid_days(DATA / grid["file"], grid["raw_rows"])
    snaps, snap_stats = choose_snapshots(sessions, invalid, count_snapshots)
    days = choose_dynamic(sessions, invalid, count_dynamic)
    provenance = {
        "sources": SOURCE_STATUS, "acn_files": ev_files, "grid_file": grid, "hardware_file": hardware,
        "session_cleaning": ev_stats, "grid_cleaning": grid_stats, "snapshot_cleaning": snap_stats,
        "dynamic_days": len(days), "dynamic_filtered_event_days_not_sampled": True,
        "dynamic_clipped_sessions": sum(meta["clipped_sessions"] for _, _, meta in days),
        "dynamic_clipped_energy_kwh": sum(meta["clipped_energy_kwh"] for _, _, meta in days),
        "station_rate": "32 A nameplate and 208 V nominal line voltage, from ACN-Sim JPL configuration",
        "energy_mapping": "Integrate timestamped measured current, clip to nameplate, close each positive "
                          "session to its recorded end-of-session meter scalar for remaining energy; "
                          "use nominal-voltage measured-current integration for raw first-slot total.",
        "grid_mapping": "Average two observed 15-minute net-demand values per 30-minute slot, then scale.",
        "covered_dates": [str(x) for x in dates_between(sessions)],
    }
    write_json(DATA / "data_provenance.json", provenance)
    return snaps, days, shapes, provenance
