#!/usr/bin/env python3
"""Run sim2d over rooms x seeds and print a summary table.
    python3 test/batch_sim.py --seeds 1 2 3 --png-dir /tmp/rs_png
"""
import argparse
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2d  # noqa: E402


def job(args):
    world, seed, png_dir = args
    png = os.path.join(png_dir, '%s_%d.png' % (world, seed)) if png_dir else None
    try:
        return sim2d.run(world, seed, png=png)
    except Exception as e:   # report, keep going
        return dict(world=world, seed=seed, error=repr(e))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--worlds', nargs='+', default=['living', 'bedroom', 'kitchen', 'baby'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--png-dir')
    ap.add_argument('-j', type=int, default=2)
    a = ap.parse_args()
    if a.png_dir:
        os.makedirs(a.png_dir, exist_ok=True)
    jobs = [(w, s, a.png_dir) for w in a.worlds for s in a.seeds]
    with Pool(a.j) as p:
        res = p.map(job, jobs)
    bad = 0
    for r in res:
        if 'error' in r:
            print('ERROR', r)
            bad += 1
            continue
        flag = ''
        if r['collided'] or r['min_foreign'] < 0.30 or r['min_fixed'] < 0.10:
            flag = '  <-- VIOLATION'
            bad += 1
        if r.get('leg_fp', 0):
            flag += '  <-- TOY CALLED A LEG'
            bad += 1
        print('%-12s seed=%-4d t=%6.1f %-9s cov=%.2f est=%.2f minF=%.3f minX=%.3f obj=%d '
              'goals=%d fail=%d chg=%d dist=%.1fm int=%.3f miss=%.2f legs=%d fp=%d '
              'plan=%.2fs%s' % (
                  r['world'], r['seed'], r['t'], r['state'], r['cov_true'], r['cov_est'],
                  r['min_foreign'], r['min_fixed'], r['n_obj'], r['goals'], r['failed'],
                  r.get('goal_changes', 0), r.get('driven', 0.0), r.get('cov_int', 0),
                  r.get('miss_int', 0), r.get('legs', 0), r.get('leg_fp', 0), r['plan_s'], flag))
    print('runs with problems:', bad)
