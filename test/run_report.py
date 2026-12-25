#!/usr/bin/env python3
"""Analysis pack for one or more RoomScout runs (for your own review / the report).

    python3 test/run_report.py ~/roomscout_maps/<run> [<run> ...] -o ~/roomscout_report \
        [--log ~/all_rooms.log]

Writes into the output folder:
  <run>_map.png          final map in world coordinates, unseen floor (pink = robot was
                         allowed to get there, orange = blocked by the 30 cm rule), objects,
                         the driven path coloured by time, start/end and numbered goals
  <run>_timeline.png     mapped area, distance to nearest object / wall-or-furniture and
                         speed over (sim) time, with the clearance rules as dashed lines
  <run>_path.csv         t, x, y, yaw, speed, min clearances (ground-truth logger data)
  overview.png           all runs side by side
  summary.csv            one line per run with all key numbers
Only reads files a run already saved (+ the world generator for the room layout).
"""
import argparse
import csv
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from analyze_run import draw, load_run, stats  # noqa: E402

CLEAR_FOREIGN, CLEAR_FIXED = 0.30, 0.10


def read_trace(run):
    rows = list(csv.DictReader(open(os.path.join(run, 'clearance_trace.csv'))))
    a = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    dt = np.diff(a['t'])
    ds = np.hypot(np.diff(a['x']), np.diff(a['y']))
    a['speed'] = np.concatenate([[0.0], np.where(dt > 0, ds / np.maximum(dt, 1e-6), 0.0)])
    return a


def goals_from_log(log, run_name, man):
    """'new goal (x, y)' lines of this run (map frame) -> world frame."""
    if not log or not os.path.exists(log):
        return []
    txt = open(log, errors='ignore').read()
    i = txt.find('run=' + run_name)
    if i < 0:
        return []
    j = txt.find('\n=== ', i)
    block = txt[i:j if j > 0 else None]
    sp = man['spawn']
    c, s = math.cos(sp.get('yaw', 0.0)), math.sin(sp.get('yaw', 0.0))
    out = []
    for m in re.finditer(r'new goal \((-?[\d.]+), (-?[\d.]+)\)', block):
        gx, gy = float(m.group(1)), float(m.group(2))
        w = (sp['x'] + c * gx - s * gy, sp['y'] + s * gx + c * gy)
        if not out or math.hypot(w[0] - out[-1][0], w[1] - out[-1][1]) > 0.05:
            out.append(w)
    return out


def run_map(r, goals, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(9, 8.5))
    sc = draw(ax, r)
    for k, (gx, gy) in enumerate(goals, 1):
        ax.plot(gx, gy, marker='*', ms=11, color='gold', mec='k', mew=0.6)
        ax.annotate(str(k), (gx, gy), xytext=(4, 4), textcoords='offset points', fontsize=7)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7)
    cb.set_label('sim time [s]')
    ax.legend(handles=[
        Patch(color=(1, 1, 1), ec='k', label='mapped free floor'),
        Patch(color=(1.0, 0.55, 0.55), label='unmapped, robot allowed there'),
        Patch(color=(1.0, 0.8, 0.4), label='unmapped, blocked by 30 cm rule'),
        Patch(fill=False, ec='tab:red', label='loose object (30 cm rule)'),
        Patch(fill=False, ec='tab:blue', label='wall/furniture (10 cm rule)'),
        Line2D([], [], marker='o', color='g', ls='', label='start'),
        Line2D([], [], marker='s', color='r', ls='', label='end'),
        Line2D([], [], marker='*', color='gold', mec='k', ls='', label='goal (in order)'),
    ], loc='upper left', bbox_to_anchor=(1.25, 1.0), fontsize=8)
    ax.set_xlabel('x [m] (world)')
    ax.set_ylabel('y [m]')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_timeline(r, tr, path):
    import matplotlib.pyplot as plt
    hist = np.array(r['rep'].get('coverage_history') or [[0, 0, 0]], float)
    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axs[0].plot(hist[:, 0], hist[:, 2], color='tab:green')
    axs[0].set_ylabel('SLAM-mapped\nfree area [m²]')
    axs[0].set_title(r['name'])
    axs[1].plot(tr['t'], tr['min_foreign'], label='nearest loose object', color='tab:red')
    axs[1].plot(tr['t'], tr['min_fixed'], label='nearest wall/furniture', color='tab:blue')
    axs[1].axhline(CLEAR_FOREIGN, ls='--', color='tab:red', lw=0.8)
    axs[1].axhline(CLEAR_FIXED, ls='--', color='tab:blue', lw=0.8)
    axs[1].set_ylim(0, min(2.0, max(1.0, float(np.nanmax(tr['min_fixed'])) + 0.1)))
    axs[1].set_ylabel('clearance from\nchassis edge [m]')
    axs[1].legend(fontsize=8, loc='upper right')
    axs[2].plot(tr['t'], tr['speed'], color='tab:gray', lw=0.8)
    axs[2].set_ylabel('speed [m/s]')
    axs[2].set_xlabel('sim time [s]')
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('-o', default='roomscout_report')
    ap.add_argument('--log', default=None, help='terminal log (tee) to read goals from')
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(a.o, exist_ok=True)
    rows, runs = [], []
    for d in a.runs:
        d = d.rstrip('/')
        r = load_run(d)
        tr = read_trace(d)
        goals = goals_from_log(a.log, r['name'], r['man'])
        run_map(r, goals, os.path.join(a.o, r['name'] + '_map.png'))
        run_timeline(r, tr, os.path.join(a.o, r['name'] + '_timeline.png'))
        with open(os.path.join(a.o, r['name'] + '_path.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'x', 'y', 'yaw', 'speed', 'min_clear_object', 'min_clear_fixed'])
            for i in range(len(tr['t'])):
                w.writerow(['%.2f' % tr['t'][i], '%.3f' % tr['x'][i], '%.3f' % tr['y'][i],
                            '%.3f' % tr['yaw'][i], '%.3f' % tr['speed'][i],
                            '%.3f' % tr['min_foreign'][i], '%.3f' % tr['min_fixed'][i]])
        s = stats(r)
        ex = r['rep'].get('explorer', {})
        summ = {}
        p = os.path.join(d, 'clearance_summary.json')
        if os.path.exists(p):
            import json
            summ = json.load(open(p))
        moving = tr['speed'] > 0.02
        mean_mv = float(tr['speed'][moving].mean()) if moving.any() else 0.0
        rows.append(dict(
            run=r['name'], stop_reason=s['reason'], sim_time_s=s['sim_time'],
            reachable_coverage_pct=s['true_cov'], all_floor_coverage_pct=s['all_floor_cov'],
            unseen_allowed_m2=s['unseen_reachable_m2'], unseen_all_m2=s['unseen_floor_m2'],
            room_floor_m2=round(float(r['allf'].sum()) * 0.0025, 2),
            driven_m=s['driven_m'],
            time_moving_pct=round(100.0 * moving.mean(), 1),
            mean_speed_when_moving=round(mean_mv, 3),
            min_clear_object_m=summ.get('min_clearance_foreign',
                                        round(float(tr['min_foreign'].min()), 3)),
            min_clear_fixed_m=summ.get('min_clearance_fixed',
                                       round(float(tr['min_fixed'].min()), 3)),
            collision=summ.get('collision'),
            goals_reached=ex.get('goals_reached'), goals_failed=ex.get('goals_failed'),
            goal_changes=ex.get('goal_changes'), objects_detected=ex.get('foreign_objects'),
            objects_in_world=sum(1 for e in r['man']['entities']
                                 if e['cls'] == 'foreign'),
            plan_time_avg_s=ex.get('plan_time_avg'), goals_logged=len(goals)))
        runs.append(r)
    with open(os.path.join(a.o, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(runs)
    cols = min(n, 2)
    rws = (n + cols - 1) // cols
    fig, axs = plt.subplots(rws, cols, figsize=(7 * cols, 6.5 * rws), squeeze=False)
    for ax, r in zip(axs.ravel(), runs):
        draw(ax, r)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(a.o, 'overview.png'), dpi=80)
    print('wrote', a.o)


if __name__ == '__main__':
    main()
