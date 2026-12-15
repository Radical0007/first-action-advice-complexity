"""Verify the workplace example and the first-switch diagnostic.

Run from the repository root with Python 3.10 or newer:
    python -B replication/experiments/replay/workday_checks.py .

For EV-level attribution, add --source PATH pointing to the 20 processed
workdays. This requires Python 3.11 and the pinned dependencies. See
replication/README.md for the input format.

The standard-library check also verifies all reference means and target
counts against the released daily peaks. Add --time for a batch of five
timing runs. Times depend on the machine and
workload. No network access is used. The program prints aggregates only.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import median, fmean
import csv
from time import perf_counter
import json
import math
import os
import sys
import tempfile
import zipfile

from last_two_slots import read

ARCHIVE = 'd0ee94a9e281f08fb201c54e6362e4c355391c738fdd345b1bdb4e296db29483'
DAY = '2019-09-06'
HIGH = 'Stress-2.5x'
LOW = 'Stress-Derate50'
TOL = 1e-8


def check(condition, label):
    if not condition:
        raise ValueError(label)


def close(a, b, label):
    check(math.isclose(float(a), float(b), abs_tol=TOL, rel_tol=0), label)


def aggregate(cases):
    day = cases[HIGH, DAY]
    t = min(t for t, row in day.items() if int(row['a4c_code']) != 0)
    a, b = day[t], day[t + 1]
    check(t == 16 and a['time_local'] == '15:00' and b['time_local'] == '15:30', 'Timing')
    for key in ('a4c_kw', 'llf_kw'):
        close(a[key], a['target_kw'], 'First request')
    close(b['llf_kw'], b['llf_hi_kw'], 'LLF upper limit')
    close(b['a4c_kw'], b['target_kw'], 'Next request')
    check([int(b[k]) for k in ('live_sessions', 'llf_finished', 'a4c_finished')] == [48, 4, 1],
          'Vehicles present during the half-hour and completed sessions')
    gain = float(b['a4c_hi_kw']) - float(b['llf_hi_kw'])
    gap = float(b['target_kw']) - float(b['llf_kw'])
    check(round(gap, 2) == 8.76 and round(gain, 1) == 14.6, 'Power differences')
    print(f'{DAY}   {HIGH}   kW   local time')
    print(f"15:00    LLF and A4C    {float(a['target_kw']):.2f}")
    print(f"15:30    request        {float(b['target_kw']):.2f}")
    print(f"         LLF limit      {float(b['llf_hi_kw']):.2f}   shortfall {gap:.2f}")
    print(f"         A4C limit      {float(b['a4c_hi_kw']):.2f}   extra available {gain:.2f}")
    print('         48 connected for all or part of the slot. Finished under LLF 4, A4C 1.')
    for scenario in (HIGH, LOW):
        records = {d: z for (s, d), z in cases.items() if s == scenario}
        check(len(records) == 20, '20 workdays')
        ok = {m: set() for m in ('llf', 'first', 'a4c')}
        totals = dict.fromkeys(ok, 0.0)
        for d, slots in records.items():
            for method in ok:
                peak = max(abs(float(r[method + '_kw']) - float(r['target_kw'])) /
                           float(r['site_kw']) for r in slots.values())
                totals[method] += peak
                if peak <= .02 + 1e-10:
                    ok[method].add(d)
        check(ok['llf'] < ok['first'] < ok['a4c'], 'Nested success dates')
        added = ok['a4c'] - ok['llf']
        kept = ok['first'] - ok['llf']
        check((len(added), len(kept)) == (3, 2), 'Change in days meeting the site target')
        share = (totals['llf'] - totals['first']) / (totals['llf'] - totals['a4c'])
        print(f'{scenario}   first switch retained {100 * share:.1f}% of the site improvement')
        print('         Extra days, first only   ' + ', '.join(sorted(kept)))
        print('         Extra days, all switches ' + ', '.join(sorted(added)))
    return t, gain


@contextmanager
def release_root(bundle):
    """Read a trusted checkout or the exact archive distributed by the authors."""
    if bundle.is_dir():
        top = bundle.resolve()
        check((top / 'replication/experiments/replay/replay.py').is_file()
              and (top / 'src/common/transport.py').is_file(), 'Expected a repository root')
        yield top
        return
    check(sha256(bundle.read_bytes()).hexdigest() == ARCHIVE,
          'Unpack the official GitHub archive and pass its root directory instead')
    with tempfile.TemporaryDirectory(prefix='dispatch-') as folder:
        with zipfile.ZipFile(bundle) as z:
            z.extractall(folder)
        yield Path(folder)


def details(bundle, source, cases, first, gain, measure):
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_MAX_THREADS'):
        os.environ[name] = '1'
    import numpy as np
    meta = {}
    for i in range(20):
        name = f'dynamic{i:02d}'
        raw = json.loads((source / (name + '.json')).read_text('utf-8-sig'))['meta']
        meta[raw['day']] = (source / (name + '.npz'), raw)
    check(set(meta) == {d for _, d in cases}, 'Processed days')
    with release_root(bundle) as folder:
        sys.path.insert(0, str(folder / 'replication/experiments/replay'))
        from replay import (A4C, CAP_KW, DT, ENERGY, METHODS, REGIMES, WindowLP,
                            dynamic, transformed)

        def inputs(day, regime, methods):
            with np.load(meta[day][0], allow_pickle=False) as raw:
                c = raw['capacity_kwh']
                demand, settings = transformed(raw['demand_kwh'], c.sum(axis=1), regime)
                factor = settings['power_derating']
                cap = c * factor
                target = WindowLP(cap).project(demand, raw['measured_grid_shape'])[0]
            ratings = np.full(len(demand), CAP_KW * DT * factor)
            return cap, demand, target, ratings, methods, 52 * CAP_KW * factor, DT

        args = inputs(DAY, HIGH, METHODS)
        cap, demand, target = args[:3]
        out, _ = dynamic(*args)
        plans = out['plans'][:2, 0]
        check(np.max(abs(plans[0, :first] - plans[1, :first])) < TOL, 'Common dispatch history')
        check(np.max(abs(plans[0, first] - plans[1, first])) > TOL, 'Different first switch')
        for i in range(2):
            close(sum(plans[i, first]), target[first], 'Power at the first switch')
        t = first + 1
        live = cap[:, t] > 0
        r = demand - plans[:, :t].sum(axis=1)
        finished = (r < 1e-9) & live[None, :]
        extra = finished[0] & ~finished[1]
        check((extra.sum(), (finished[1] & ~finished[0]).sum()) == (3, 0), 'Three additional EVs')
        hi = np.minimum(r, cap[:, t]) / DT
        for i, rule in enumerate(('llf', 'a4c')):
            close(hi[i].sum(), cases[HIGH, DAY][t][rule + '_hi_kw'], 'Aggregate limit')
        delta = hi[1] - hi[0]
        close(delta.sum(), gain, 'Total available power')
        both = live & ~finished[0] & ~finished[1]
        part = delta[extra].sum()
        other = delta[both].sum()
        close(part + other, gain, 'Attribution')
        check(round(float(part), 1) == 5.9, 'Contribution of the three EVs')
        print('Change in available power, computed from EV states')
        print(f'         Three additional EVs      {part:.5f} kW')
        print(f'         EVs available under both  {other:.5f} kW')
        print(f'         Total change              {gain:.5f} kW')
        if not measure:
            return
        print('Over 20 workdays, five repetitions. A4C execution only, excluding reference planning and I/O.')
        for scenario in REGIMES:
            batch = [(day, inputs(day, scenario, [(A4C, 3, ENERGY)])) for day in meta]
            dynamic(*batch[0][1])
            results = []
            for _ in range(5):
                elapsed, active, scores = 0.0, 0, 0
                for d, args in batch:
                    start = perf_counter()
                    out, stats = dynamic(*args)
                    elapsed += perf_counter() - start
                    active += stats['active_slots']
                    scores += stats['score_calls']
                    rows = cases[scenario, d]
                    check([int(rows[t]['a4c_code']) for t in range(28)] == out['codes'][0, 0].tolist(),
                          'Archived indices')
                    for slot, x in enumerate(out['plans'][0, 0].sum(axis=1) / DT):
                        close(x, rows[slot]['a4c_kw'], 'Archived power')
                check(active == 550, 'Active half-hours')
                results.append(elapsed * 1000 / active)
            print(f'{scenario}   {scores} scores in {active} active slots   '
                  f'median {median(results):.2f} ms per active slot   '
                  + ', '.join(f'{x:.3f}' for x in results), flush=True)


def check_references(cases, daily, summary):
    """Verify mean errors, target counts, daily membership and the controller comparison."""
    with daily.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    reported = json.loads(summary.read_text('utf-8-sig'))
    dates = sorted({day for _, day in cases})
    regimes = ('Nominal', HIGH, LOW)
    check(len(rows) == 180 and len(dates) == 20, 'Reference experiment size')
    check(set(reported) == {'published', 'peak', 'ramp'}, 'Three reference selections')
    for name, settings in reported.items():
        check(set(settings) == set(regimes), 'Three scenarios per selection')
        for regime, stats in settings.items():
            selected = sorted((r for r in rows if r['reference'] == name and r['regime'] == regime),
                              key=lambda r: int(r['day']))
            check([int(r['day']) for r in selected] == list(range(1, 21)), '20 paired days')
            check(stats['days'] == len(selected), 'Day count')
            if name != 'published':
                count = sum(float(r['daily_power_change_kw']) > 1e-6 for r in selected)
                check(stats['changed_days'] == count == 20, 'New reference plans')
                for r in selected:
                    check(0 <= float(r['l1_gap']) <= 1e-7 and 0 <= float(r['residual']) <= 1e-8,
                          'Reference LP residuals')
                    check(0 <= float(r['new_secondary_kw']) <= float(r['old_secondary_kw']) + TOL,
                          'Secondary objective')
                for key, label in [('l1_gap', 'largest_total_absolute_error_gap_kwh'),
                                   ('residual', 'largest_residual_kwh'),
                                   ('daily_power_change_kw', 'biggest_power_change_kw')]:
                    close(max(float(r[key]) for r in selected), stats[label], label)
            methods = stats['methods']
            for method in ('llf', 'first', 'a4c', 'portfolio'):
                for norm in ('site', 'online'):
                    errors = [float(r[method + '_' + norm + '_pct']) for r in selected]
                    check(all(0 <= e and math.isfinite(e) for e in errors), 'Nonnegative peaks')
                    if name == 'published':
                        for date, value in zip(dates, errors):
                            slots = cases[regime, date].values()
                            peak = max(100 * abs(float(t[method + '_kw']) - float(t['target_kw']))
                                       / float(t[norm + '_kw']) for t in slots if float(t[norm + '_kw']) > 0)
                            close(peak, value, 'Controller comparison daily peak')
                    close(fmean(errors), methods[method]['mean_' + norm + '_pct'], 'Daily mean')
                    count = sum(e <= 2 + TOL for e in errors)
                    check(count == methods[method][norm + '_days'], 'Days within 2%')
            llf, a4c = methods['llf'], methods['a4c']
            gain = 100 * (1 - a4c['mean_site_pct'] / llf['mean_site_pct'])
            close(gain, stats['a4c_site_reduction_pct'], 'Average site error reduction')
            if regime != 'Nominal':
                check(gain > 0, 'Site comparison')
                difference = a4c['mean_online_pct'] - llf['mean_online_pct']
                check(difference > 0 if name == 'published' else difference < 0, 'Online ranking')
                if name == 'ramp':
                    check(llf['site_days'] == 20, 'LLF site target with ramp minimization')
                print(f"{name:10s} {regime:16s}   site reduction {gain:5.2f}%   "
                      f"LLF site days {llf['site_days']:2d}   "
                      f"mean online error LLF {llf['mean_online_pct']:.3f}%, A4C {a4c['mean_online_pct']:.3f}%")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path, help='repository directory or code archive')
    p.add_argument('--source', type=Path, help='folder holding the 20 processed day pairs')
    p.add_argument('--time', action='store_true', help='repeat computing times with --source')
    p.add_argument('--daily', type=Path, default=Path(__file__).with_name('reference_days.csv'),
                   help='daily error file to check')
    p.add_argument('--summary', type=Path, default=Path(__file__).with_name('reference_choice.json'),
                   help='summary file to check')
    args = p.parse_args()
    if args.time and not args.source:
        p.error('--time requires --source')
    cases = read(args.bundle)
    first, gain = aggregate(cases)
    check_references(cases, args.daily, args.summary)
    if args.source:
        details(args.bundle, args.source, cases, first, gain, args.time)
    else:
        print('EV-level attribution and timing require --source. See the module documentation.')


if __name__ == '__main__':
    main()
