"""Secondary objectives for the workplace reference plans in Section VII-D.

Use Python 3.11, pinned requirements and 20 processed day files as
described in replication/README.md. Run from the repository root:

    python -B replication/experiments/replay/reference_choice.py . --source PATH

The same three controllers and first-switch comparison are used for every
reference. Both secondary objectives keep the original minimum total
absolute deviation from the scaled signal. Peak limits the largest single
deviation and ramp limits the largest change between consecutive slots.
This sensitivity analysis is separate from the fixed plans in Table II.
No session data or identifiers are written.
"""
from pathlib import Path
import sys
import os
import argparse
import json
import csv
from workday_checks import release_root, check

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_MAX_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from scipy import sparse


def new_model(original, second, solve, report, slot_hours):
    """For fixed optimal L1 distance, minimize a second convex objective."""
    class Model(original):
        def project(self, demand, shape, p0=None):
            check(p0 is None, 'This check is for reference plans over a whole day')
            old, _, signal, optimum, _ = super().project(demand, shape)
            # Decisions are EV-slot flows, absolute errors, and one peak value.
            n, m, T = self.size, self.n, self.slots
            eye = sparse.eye(T, format='csr')
            totals = self.cols
            z = sparse.csr_matrix((T, 1))
            blocks = [sparse.hstack([totals, -eye, z]),
                      sparse.hstack([-totals, -eye, z]),
                      sparse.csr_matrix(np.r_[np.zeros(n), np.ones(T), 0.0])]
            rhs = [signal, -signal, [optimum]]
            if second == 'peak':
                blocks.append(sparse.hstack([sparse.csr_matrix((T, n)), eye, -np.ones((T, 1))]))
                rhs.append(np.zeros(T))
                metric = lambda v: np.max(np.abs(v-signal))
            elif second == 'ramp':
                steps = totals[1:] - totals[:-1]
                for sign in (1, -1):
                    blocks.append(sparse.hstack([sign*steps, sparse.csr_matrix((T-1, T)),
                                                 -np.ones((T-1, 1))]))
                    rhs.append(np.zeros(T-1))
                metric = lambda v: np.max(np.abs(np.diff(v)))
            else:
                raise ValueError(second)
            eq = sparse.hstack([self.rows, sparse.csr_matrix((m, T + 1))], format='csr')
            result = solve(np.r_[np.zeros(n+T), 1.0], A_eq=eq, b_eq=demand,
                           A_ub=sparse.vstack(blocks, format='csr'), b_ub=np.concatenate(rhs),
                           bounds=np.vstack((self.bounds, np.tile([[0, None]], (T+1, 1)))))
            check(result.success, result.message)
            x = result.x[:n]
            plan = self.cols @ x
            schedule = np.zeros_like(self.capacities)
            schedule[self.row, self.col] = x
            gap = abs(float(np.abs(plan-signal).sum())-optimum)
            residual = max(float(np.max(abs(self.rows @ x - demand))),
                           float(np.max(-x)), float(np.max(x-self.maxima)))
            check(gap < 1e-7 and residual < 1e-8, 'First objective and EV feasibility')
            check(abs(metric(plan)-result.fun) < 1e-7 and metric(plan) <= metric(old)+1e-7,
                  'Second objective')
            report.append(dict(l1_gap=gap, residual=residual,
                               daily_power_change_kw=float(np.max(abs(plan-old)) / slot_hours),
                               old_secondary_kw=float(metric(old) / slot_hours),
                               new_secondary_kw=float(metric(plan) / slot_hours)))
            return plan, schedule, signal, optimum, residual
    return Model


def summarize(rows, details, name, regime, daily):
    days = [dict(reference=name, regime=regime, day=i+1) for i in range(len(rows))]
    metrics = {}
    for method in ['llf', 'first', 'a4c', 'portfolio']:
        measures = []
        for day in rows:
            site = [float(x['site_kw']) for x in day]
            online = [float(x['online_kw']) for x in day]
            errors = [abs(float(x[method+'_kw']) - float(x['target_kw'])) for x in day]
            measures.append([100*max(e/c for e, c in zip(errors, limits) if c > 0)
                             for limits in (site, online)])
        arr = np.array(measures)
        for day, (site, online) in zip(days, measures):
            day[method + "_site_pct"] = float(site)
            day[method + "_online_pct"] = float(online)
        metrics[method] = dict(mean_site_pct=float(arr[:, 0].mean()),
                               mean_online_pct=float(arr[:, 1].mean()),
                               site_days=int(sum(arr[:, 0] <= 2.0+1e-8)),
                               online_days=int(sum(arr[:, 1] <= 2.0+1e-8)))
    m = metrics
    rel = 100*(1-m['a4c']['mean_site_pct']/m['llf']['mean_site_pct'])
    summary = dict(days=len(rows), methods=m, a4c_site_reduction_pct=rel)
    if details:
        check(len(details) == len(rows), 'One optimization per day')
        summary.update(changed_days=sum(1 for d in details if d['daily_power_change_kw']>1e-6),
                       largest_total_absolute_error_gap_kwh=max(d['l1_gap'] for d in details),
                       largest_residual_kwh=max(d['residual'] for d in details),
                       biggest_power_change_kw=max(d['daily_power_change_kw'] for d in details))
    for i, day in enumerate(days):
        day.update(details[i] if details else
                   dict(l1_gap="", residual="", daily_power_change_kw=0.,
                        old_secondary_kw="", new_secondary_kw=""))
        daily.append(day)
    return summary


def run(bundle, path):
    output, daily = {}, []
    with release_root(bundle) as folder:
        base = folder / 'replication/experiments/replay'
        sys.path.insert(0, str(base))
        import replay
        from common.transport import solve
        original = replay.WindowLP
        with (base / 'slots.csv').open(encoding='utf8', newline='') as stream:
            data = list(csv.DictReader(stream))
        try:
            for name in ('published', 'peak', 'ramp'):
                output[name] = {}
                for setting in replay.REGIMES:
                    details = []
                    replay.WindowLP = (original if name == 'published' else
                                       new_model(original, name, solve, details, replay.DT))
                    obs = [list(replay.run_case(path, i, setting)) for i in range(20)]
                    check(all(len(x) == 28 for x in obs), 'Expected 28 slots')
                    if name == 'published':
                        ref = [row for row in data if row['regime'] == setting]
                        check(len(ref) == 20 * 28, 'Archived rows')
                        for i, a in enumerate(row for d in obs for row in d):
                            for k, v in a.items():
                                val = ref[i][k]
                                if str(v) != val:
                                    check(abs(float(v)-float(val)) < 1e-8, k + ' mismatch')
                    t = summarize(obs, details, name, setting, daily)
                    output[name][setting] = t
                    print(f"{name:9s}  {setting:16s}   mean site reduction {t['a4c_site_reduction_pct']:.2f}%"
                          f"   different plans {t.get('changed_days', 0)}/20", flush=True)
        finally:
            replay.WindowLP = original
            sys.path.remove(str(base))
    return output, daily


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bundle', type=Path, help='repository directory or code archive')
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--out', type=Path, help='new JSON file for means and counts')
    ap.add_argument('--daily', type=Path, help='new CSV file for daily peak errors and LP checks')
    a = ap.parse_args()
    if a.out and a.daily and a.out.resolve() == a.daily.resolve():
        ap.error('Use different filenames')
    for dest in (a.out, a.daily):
        if dest and dest.exists():
            ap.error('Choose a new output file: ' + str(dest))
    result, days = run(a.bundle, a.source)
    if a.out:
        with a.out.open('x', encoding='utf8') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
    if a.daily:
        with a.daily.open('x', encoding='utf8', newline='') as f:
            w = csv.DictWriter(f, days[0].keys(), lineterminator='\n')
            w.writeheader()
            w.writerows(days)
