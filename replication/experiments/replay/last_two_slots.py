"""Recompute the retrospective two-slot comparison using public aggregates.

Python 3.10+, standard library only. From an extracted tsg-v1.4 tree, run
    python replication/experiments/replay/last_two_slots.py replication/experiments/replay/slots.csv
The first argument may instead be a zip containing the same CSV.
No ACN records or other per-vehicle inputs are needed.

This is a retrospective calculation conditional on A4C's previous decisions.
It does not implement a different communications protocol.
"""
import argparse
import csv
import io
import math
import zipfile
from collections import defaultdict
from pathlib import Path

CSV_NAME = 'replication/experiments/replay/slots.csv'
TOL = 1e-8


def read(path):
    if path.is_dir():
        path = path / CSV_NAME
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            (key,) = [k for k in z.namelist() if k == CSV_NAME or k.endswith('/' + CSV_NAME)]
            data = z.read(key)
    else:
        data = path.read_bytes()
    cases = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
        case = (row['regime'], row['date'])
        t = int(row['slot'])
        if t in cases[case] or not 0 <= t < 28:
            raise ValueError(f'Duplicate or invalid slot in {case}')
        if float(row['online_kw']) < 0.0:
            raise ValueError('Negative online rating')
        cases[case][t] = row
    if len(cases) != 60 or any(len(d) != 28 for d in cases.values()):
        raise ValueError('Expected three settings, 20 days per setting and 28 half-hours per day')
    return cases


def evaluate(data):
    rows = [data[t] for t in sorted(data) if float(data[t]['online_kw']) > 0.0]
    x, y = rows[-2:]
    if int(x['slot']) + 1 != int(y['slot']):
        raise ValueError('The two active slots in the released data should be consecutive')
    p, r = [float(v['target_kw']) for v in (x, y)]
    c, d = [float(v['online_kw']) for v in (x, y)]
    lo, hi = float(x['a4c_lo_kw']), float(x['a4c_hi_kw'])
    q, s = [float(v['a4c_kw']) for v in (x, y)]

    # Each remaining EV must finish. The two equal-length slots therefore
    # have fixed total power q+s. The first total can be anywhere in [lo, hi].
    # Equal signed relative errors minimize the larger absolute relative error
    # without bounds. Project this point onto the feasible first-slot interval.
    h = (q + s - p - r) / (c + d)
    a = max(lo, min(hi, p + h * c))
    b = q + s - a
    previous = max(abs(float(v['a4c_kw']) - float(v['target_kw'])) / float(v['online_kw'])
                   for v in rows[:-2])
    before = max(previous, abs(q - p) / c, abs(s - r) / d)
    after = max(previous, abs(a - p) / c, abs(b - r) / d)
    if (not lo - TOL <= q <= hi + TOL or not -TOL <= b <= d + TOL
            or after > before + TOL or not math.isclose(a + b, q + s, abs_tol=TOL)):
        raise ValueError('Power balance, bounds or objective inconsistent')
    return dict(regime=x['regime'], day=x['date'], first=x['time_local'], second=y['time_local'],
                target1=p, target2=r, online1=c, online2=d, lo=lo, hi=hi, q1=q, q2=s,
                revised1=a, revised2=b, original_peak_pct=100 * before,
                revised_peak_pct=100 * after, improved=after < before - TOL,
                original_met=before <= .02 + 1e-10, revised_met=after <= .02 + 1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='released CSV, code zip or repository folder')
    parser.add_argument('--out', type=Path, help='optional new CSV with one row per workday and scenario')
    args = parser.parse_args()
    obs = [evaluate(data) for key, data in sorted(read(args.source).items())]
    for setting in sorted({x['regime'] for x in obs}):
        rows = [x for x in obs if x['regime'] == setting]
        if len(rows) != 20:
            raise ValueError('Expected 20 workdays')
        dates = [x['day'] for x in rows if x['improved']]
        print(f'{setting}   days improved {len(dates)}/20   days meeting 2% '
              f'{sum(x["original_met"] for x in rows)} -> {sum(x["revised_met"] for x in rows)}')
        if dates:
            print('    ' + ', '.join(dates))
    (r,) = [x for x in obs if x['day'] == '2019-09-11' and x['regime'] == 'Stress-2.5x']
    print('2019-09-11   Stress-2.5x   kW   local time')
    print(f'{r["first"]}   {r["q1"]:.2f} -> {r["revised1"]:.2f}')
    print(f'{r["second"]}   {r["q2"]:.2f} -> {r["revised2"]:.2f}')
    print(f'Online peak   {r["original_peak_pct"]:.1f}% -> {r["revised_peak_pct"]:.1f}%')
    if args.out:
        with args.out.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, list(obs[0]))
            writer.writeheader()
            writer.writerows(obs)


if __name__ == '__main__':
    main()
