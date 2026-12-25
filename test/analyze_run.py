#!/usr/bin/env python3
"""Draw what a Gazebo run did: route coloured by time, ground-truth objects, and the reachable
floor the map never covered (pink). Uses only the files a run writes to
~/roomscout_maps/<run>/ plus the seeded world (regenerated).
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from roomscout_autonomy import world_gen  # noqa: E402
from roomscout_autonomy.core import evaluation, geom2d  # noqa: E402


def load_run(d):
    name = os.path.basename(os.path.normpath(d))
    m = re.match(r'(.+)_seed(\d+)_', name)
    world, seed = m.group(1), int(m.group(2))
    man = world_gen.generate(world, seed)
    raw = open(os.path.join(d, 'map_raw.pgm'), 'rb').read()
    hdr = raw.split(b'\n', 3)
    w, h = map(int, hdr[1].split())
    img = np.flipud(np.frombuffer(hdr[3], np.uint8).reshape(h, w))
    g = np.full(img.shape, -1, np.int16)
    g[img == 254] = 0
    g[img == 0] = 100
    y = open(os.path.join(d, 'map_raw.yaml')).read()
    org = [float(v) for v in y.split('origin: [')[1].split(']')[0].split(',')]
    xs = [p['x'] for e in man['entities'] for p in e['prims']]
    ys = [p['y'] for e in man['entities'] for p in e['prims']]
    gw, x0, y0 = evaluation.map_to_world_grid(g.ravel(), w, h, 0.05, org[0], org[1],
                                              man['spawn'], margin=0.4,
                                              bounds=(min(xs), min(ys), max(xs), max(ys)))
    floor = evaluation.reachable_floor(man, x0, y0, gw.shape[1], gw.shape[0], 0.05)
    allf = evaluation.room_floor(man, x0, y0, gw.shape[1], gw.shape[0], 0.05)
    rows = list(csv.DictReader(open(os.path.join(d, 'clearance_trace.csv'))))
    t = np.array([float(r['t']) for r in rows])
    P = np.array([[float(r['x']), float(r['y'])] for r in rows])
    rep = json.load(open(os.path.join(d, 'mission_report.json')))
    summ = json.load(open(os.path.join(d, 'clearance_summary.json'))) \
        if os.path.exists(os.path.join(d, 'clearance_summary.json')) else {}
    return dict(name=name, man=man, gw=gw, x0=x0, y0=y0, floor=floor, allf=allf,
                t=t - t[0], P=P,
                rep=rep, summ=summ)


def stats(r):
    dist = float(np.sum(np.hypot(*np.diff(r['P'], axis=0).T))) if len(r['P']) > 1 else 0.0
    unseen = r['floor'] & (r['gw'] != 0)
    cov = 100.0 * (r['floor'] & (r['gw'] == 0)).sum() / max(1, r['floor'].sum())
    return dict(run=r['name'], sim_time=round(float(r['t'][-1]), 1), driven_m=round(dist, 1),
                true_cov=round(cov, 1), unseen_reachable_m2=round(unseen.sum() * 0.0025, 2),
                all_floor_cov=round(100.0 * (r['allf'] & (r['gw'] == 0)).sum()
                                    / max(1, r['allf'].sum()), 1),
                unseen_floor_m2=round((r['allf'] & (r['gw'] != 0)).sum() * 0.0025, 2),
                reason=r['rep'].get('reason'),
                goals=r['rep'].get('explorer', {}).get('goals_reached'),
                failed=r['rep'].get('explorer', {}).get('goals_failed'))


def draw(ax, r):
    from matplotlib.patches import Circle, Polygon
    gw = r['gw']
    rgb = np.full(gw.shape + (3,), 0.6)
    rgb[gw == 0] = 1.0
    rgb[gw == 100] = 0.0
    rgb[r['allf'] & (gw != 0)] = [1.0, 0.8, 0.4]      # unseen floor the robot may not approach
    rgb[r['floor'] & (gw != 0)] = [1.0, 0.55, 0.55]   # unseen floor it could have approached
    ax.imshow(rgb, origin='lower', extent=(r['x0'], r['x0'] + gw.shape[1] * 0.05,
                                           r['y0'], r['y0'] + gw.shape[0] * 0.05))
    for e in r['man']['entities']:
        col = {'fixed': 'tab:blue', 'foreign': 'tab:red', 'floor': 'tab:green'}[e['cls']]
        for p in e['prims']:
            if p['type'] == 'box':
                ax.add_patch(Polygon(geom2d.box_poly(p), fill=False, ec=col, lw=0.8))
            else:
                ax.add_patch(Circle((p['x'], p['y']), p['r'], fill=False, ec=col, lw=0.8))
    sc = ax.scatter(r['P'][:, 0], r['P'][:, 1], c=r['t'], cmap='viridis', s=5)
    ax.plot(*r['P'][0], 'go', ms=8)
    ax.plot(*r['P'][-1], 'rs', ms=8)
    s = stats(r)
    ax.set_title('%s\nreachable cov %.1f%% (pink %.2fm²)  all floor %.1f%% (+orange)\n'
                 '%.0fs  %.1fm driven  stop: %s'
                 % (s['run'], s['true_cov'], s['unseen_reachable_m2'], s['all_floor_cov'],
                    s['sim_time'], s['driven_m'], s['reason']), fontsize=8)
    ax.set_aspect('equal')
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('-o', default='run_analysis.png')
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    runs = [load_run(d) for d in a.runs]
    n = len(runs)
    cols = min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(7 * cols, 6.5 * rows), squeeze=False)
    for ax, r in zip(axs.ravel(), runs):
        draw(ax, r)
        print(json.dumps(stats(r)))
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(a.o, dpi=70)
    print('wrote', a.o)


if __name__ == '__main__':
    main()
