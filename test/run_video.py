#!/usr/bin/env python3
"""Make an MP4 of one RoomScout run, RViz-style 2D, from the files the run saved.

    python3 test/run_video.py ~/roomscout_maps/<run> [--fps 4] [-o out.mp4]

Left of the legend = what the ROBOT knew at that moment (map frame):
  grey/white/black   its SLAM map (unknown / free / occupied)
  red shading        its 30 cm keep-out zone around things it took for loose objects
  blue shading       its 10 cm keep-out zone around walls / furniture
  green tint         where its centre may stand (any heading)
  yellow tint        narrow lanes it may only drive through lined up
  red dots           remembered object hits; small green dots = current LiDAR scan
  blue line / star   planned path and current goal; magenta x = spots it crossed off
  orange numbers     the planned tour: viewing spots in visiting order (1 = next)
  blue rings         thin posts it recognised as furniture legs (10 cm rule)
  blue box           the robot where it believed it was
Inspector overlay (ground truth, the robot never saw this):
  dark red / purple  true loose objects / walls+furniture (at LiDAR height);
                     dashed: their 30 cm / 10 cm rule limits (black box must stay out)
  black box + trail  where the robot really was
  numbers top-left   true distance from the chassis edge right now (and minimum so far)

Needs the explorer snapshots in <run>/explorer_debug (written every 1 s by the
explorer when debug_dir is set, which the launch file does). Uses ffmpeg if
installed, else imageio-ffmpeg, else writes an animated GIF.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from roomscout_autonomy import world_gen  # noqa: E402
from roomscout_autonomy.core import geom2d  # noqa: E402
from roomscout_autonomy.core import robot as R  # noqa: E402
from roomscout_autonomy.core.planner import GridInfo, GridPlanner  # noqa: E402


def load(run):
    name = os.path.basename(os.path.normpath(run))
    m = re.match(r'(.+)_seed(\d+)_', name)
    man = world_gen.generate(m.group(1), int(m.group(2)))
    snaps = []
    for f in sorted(glob.glob(os.path.join(run, 'explorer_debug', 'explorer_*.npz'))):
        t = float(re.search(r'explorer_([\d.]+)\.npz', f).group(1))
        snaps.append((t, f))
    rows = list(csv.DictReader(open(os.path.join(run, 'clearance_trace.csv'))))
    tr = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    rep = {}
    if os.path.exists(os.path.join(run, 'mission_report.json')):
        rep = json.load(open(os.path.join(run, 'mission_report.json')))
    return name, man, snaps, tr, rep


def path_len(p):
    p = np.asarray(p, float)
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def build_commentary(snaps, T, tr, V, VR, VC, rep):
    """Plain-language events for the commentator box: [(t, text, colour)]."""
    ev = []
    prev = None
    last_obj = -99.0
    for t, f in snaps:
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        s = dict(state=str(d['state']), status=str(d['status']),
                 goal=np.asarray(d['goal'], float), pose=np.asarray(d['pose'], float),
                 path=np.asarray(d['path'], float), in_lane=bool(d['in_lane']),
                 closed=len(d['closed']), black=len(d['blacklist']),
                 legs=len(d['legs']) if 'legs' in d.files else 0,
                 tour=len(d['tour']) if 'tour' in d.files else 0,
                 objs=len(d['foreign']))
        if prev is None:
            ev.append((t, 'Start: scanning the room from where I stand.', 'k'))
        else:
            g, pg = s['goal'], prev['goal']
            if np.all(np.isfinite(g)) and (not np.all(np.isfinite(pg))
                                           or math.hypot(*(g - pg)) > 0.12):
                L = path_len(s['path'])
                left = (np.all(np.isfinite(pg))
                        and math.hypot(*(prev['pose'][:2] - pg)) > 0.25
                        and prev['state'] == 'EXPLORING')
                msg = ('New target (%.1f, %.1f), %.1f m of path%s.'
                       % (g[0], g[1], L, ', %d more spots planned' % (s['tour'] - 1)
                          if s['tour'] > 1 else ''))
                if left:
                    msg = 'Re-planned on the move: old target already seen. ' + msg
                ev.append((t, msg, 'royalblue'))
            if s['state'] != prev['state']:
                st = s['state']
                if st == 'ARRIVED':
                    ev.append((t, 'Reached the viewing spot, looking around.', 'k'))
                elif st == 'RECOVERY':
                    ev.append((t, 'Stuck: backing out along my own trail.', 'darkorange'))
                elif st == 'EXPLORING' and prev['state'] in ('ARRIVED', 'RECOVERY'):
                    ev.append((t, 'Moving on.', 'k'))
            if s['in_lane'] and not prev['in_lane']:
                ev.append((t, 'Entering a narrow gap: lined up, driving slowly.', 'darkorange'))
            if prev['in_lane'] and not s['in_lane']:
                ev.append((t, 'Through the narrow gap.', 'darkgreen'))
            if s['closed'] > prev['closed']:
                ev.append((t, 'A gap is too tight for the rules: closed it, planning '
                              'around.', 'firebrick'))
            if s['black'] > prev['black']:
                ev.append((t, 'Crossed off a spot (nothing more to see there).', 'grey'))
            if s['legs'] > prev['legs']:
                ev.append((t, 'Recognised furniture legs (%d posts): 10 cm rule for '
                              'those.' % s['legs'], 'purple'))
            if s['objs'] >= prev['objs'] + 8 and t - last_obj > 15.0:
                last_obj = t
                ev.append((t, 'Spotted more loose objects: keeping 30 cm away.', 'firebrick'))
            nf = 'no reachable frontier' in s['status']
            if (nf and 'no reachable frontier' not in prev['status']
                    and s['state'] == 'EXPLORING'):
                ev.append((t, 'Target dropped: what it was for has been seen on the way. '
                              'No other spot shows 10+ new cells - double-checking (the '
                              'map can flicker) before finishing.', 'darkorange'))
            if 'too tight' in s['status'] and s['status'] != prev['status']:
                ev.append((t, 'Measured a gap up close: too tight, staying out.', 'firebrick'))
            if s['state'] == 'COMPLETE' and prev['state'] != 'COMPLETE':
                m = re.search(r'unknown (\d+) cells.*?targets \d+ \((\d+) visible', s['status'])
                if m:
                    ev.append((t, 'Done: nothing left to see. %.1f m2 still grey is behind '
                                  'walls or inside furniture; %s cells visible from any legal '
                                  'spot.' % (int(m.group(1)) * 0.0025, m.group(2)),
                               'darkgreen'))
                else:
                    ev.append((t, 'Done: nothing left to see.', 'darkgreen'))
        prev = s
    # safety-filter slow-downs and close approaches (from the trace)
    if VC is not None:
        slow = VR > VC + 0.02
        on = False
        for i in range(len(T)):
            if slow[i] and not on:
                ev.append((T[i], 'Close to something: safety filter slows me to %.2f m/s.'
                           % VC[i], 'firebrick'))
                on = True
            elif on and not slow[i:i + 10].any():
                ev.append((T[i], 'Clear again: back to normal speed.', 'darkgreen'))
                on = False
    best = 9.0
    for i in range(len(T)):
        mf = tr['min_foreign'][i]
        if mf < 0.36 and mf < best - 0.01:
            best = mf
            ev.append((T[i], 'Closest to a loose object so far: %.3f m (limit 0.30).' % mf,
                       'purple'))
    if rep.get('reason'):
        ev.append((max(T[-1], snaps[-1][0]) + 1.0, 'Mission ended: %s, %.0f s, SLAM map '
                   '%s%% complete. Map saved.'
                   % (rep['reason'], rep.get('sim_time', T[-1]), rep.get('coverage_pct', '?')),
                   'k'))
    ev.sort(key=lambda e: e[0])
    return ev


class ToMap:
    """world (ground truth) -> map frame (map frame = robot start pose)."""
    def __init__(self, spawn):
        self.x, self.y, self.yaw = spawn['x'], spawn['y'], spawn.get('yaw', 0.0)
        self.c, self.s = math.cos(-self.yaw), math.sin(-self.yaw)

    def pt(self, x, y):
        dx, dy = np.asarray(x) - self.x, np.asarray(y) - self.y
        return self.c * dx - self.s * dy, self.s * dx + self.c * dy

    def yaw_(self, a):
        return a - self.yaw


def prim_patch(p, tm, **kw):
    from matplotlib.patches import Circle, Polygon
    if p['type'] == 'box':
        poly = np.array(geom2d.box_poly(p))
        x, y = tm.pt(poly[:, 0], poly[:, 1])
        return Polygon(np.stack([x, y], 1), closed=True, fill=False, **kw)
    x, y = tm.pt(p['x'], p['y'])
    return Circle((x, y), p['r'], fill=False, **kw)


TOY = '#c00000'      # truth: loose objects and their 30 cm limit (dark red)
WALL = '#6a00c8'     # truth: walls/furniture and their 10 cm limit (purple)


def prim_zone(p, tm, d, **kw):
    """Outline of everything within d of a (convex) true object: the rule boundary. The true
    chassis (black box) must stay outside it.
    """
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull
    if p['type'] == 'box':
        poly = np.array(geom2d.box_poly(p))
        x, y = tm.pt(poly[:, 0], poly[:, 1])
        r = 0.0
    else:
        x, y = tm.pt(np.array([p['x']]), np.array([p['y']]))
        r = p['r']
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts = np.concatenate([np.stack([np.atleast_1d(x)[i] + (r + d) * np.cos(a),
                                    np.atleast_1d(y)[i] + (r + d) * np.sin(a)], 1)
                          for i in range(len(np.atleast_1d(x)))])
    h = ConvexHull(pts)
    return Polygon(pts[h.vertices], closed=True, fill=False, **kw)


def robot_box(x, y, yaw, **kw):
    from matplotlib.patches import Polygon
    return Polygon(np.array(R.footprint_polygon(x, y, yaw)), closed=True, **kw)


def layers_for(f, planner, cache):
    if f in cache:
        return cache[f]
    z = np.load(f, allow_pickle=True)
    g = z['grid']
    h, w = g.shape
    info = GridInfo(float(z['res']), float(z['ox']), float(z['oy']), w, h)
    closed = [tuple(c) for c in z['closed']] if 'closed' in z else []
    seen = z['seen'] if 'seen' in z else None
    fc = np.asarray(z['foreign']).reshape(-1, 2)
    legs = np.asarray(z['legs']).reshape(-1, 2) if 'legs' in z.files else np.zeros((0, 2))
    if len(legs) and fc.size:       # recognised furniture legs: 10 cm rule, like the robot
        fc = fc[np.min(np.hypot(fc[:, None, 0] - legs[None, :, 0],
                                fc[:, None, 1] - legs[None, :, 1]), axis=1) > 0.06]
    L = planner.build_layers(g.ravel(), info, fc, closed, seen, legs)
    if fc.size:
        from scipy.spatial import cKDTree
        ys_, xs_ = np.mgrid[0:h, 0:w]
        q = np.stack([info.ox + (xs_.ravel() + 0.5) * info.res,
                      info.oy + (ys_.ravel() + 0.5) * info.res], 1)
        d_obj = np.minimum(cKDTree(fc).query(q, distance_upper_bound=1.0)[0], 9.0).reshape(h, w)
    else:
        d_obj = np.full((h, w), 9.0)
    out = dict(z={k: z[k] for k in z.files}, info=info, L=L, d_obj=d_obj)
    cache.clear()
    cache[f] = out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('-o', default=None)
    ap.add_argument('--fps', type=float, default=4.0, help='frames are 0.5 s apart: 4 = 2x speed')
    ap.add_argument('--dpi', type=int, default=80)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    run = a.run.rstrip('/')
    name, man, snaps, tr, rep = load(run)
    if not snaps:
        print('no explorer snapshots in %s/explorer_debug - nothing to draw' % run)
        return 1
    out = a.o or os.path.join(run, name + '.mp4')
    tm = ToMap(man['spawn'])
    fixed = [p for e in man['entities'] if e['cls'] == 'fixed' for p in e['prims']
             if p['z0'] <= R.LIDAR_Z <= p.get('z1', 9)]
    legs = [p for e in man['entities'] if e['cls'] == 'fixed' for p in e['prims']
            if p['z0'] < geom2d.ROBOT_HEIGHT and not (p['z0'] <= R.LIDAR_Z <= p.get('z1', 9))]
    objs = [p for e in man['entities'] if e['cls'] == 'foreign' for p in e['prims']]
    # view: the room in map frame
    allx, ally = [], []
    for p in fixed + objs:
        x, y = tm.pt(p['x'], p['y'])
        allx.append(x)
        ally.append(y)
    pad = 1.0
    xlim = (min(allx) - pad, max(allx) + pad)
    ylim = (min(ally) - pad, max(ally) + pad)
    t0 = tr['t'][0]
    T = tr['t'] - t0
    gx, gy = tm.pt(tr['x'], tr['y'])
    gyaw = tm.yaw_(tr['yaw'])
    # true speed / turn rate (logged by the clearance logger from ground truth;
    # older runs: differentiated from the 2 Hz pose trace)
    if 'v' in tr:
        V, W = tr['v'], tr['w']
    else:
        dt_ = np.maximum(np.gradient(T), 1e-3)
        V = (np.gradient(tr['x']) * np.cos(tr['yaw'])
             + np.gradient(tr['y']) * np.sin(tr['yaw'])) / dt_
        W = np.gradient(np.unwrap(tr['yaw'])) / dt_
    VC = tr.get('v_cmd')
    VR = tr.get('v_cmd_raw')
    WC = tr.get('w_cmd')
    events = build_commentary(snaps, T, tr, V, VR, VC, rep)
    planner = GridPlanner()
    cache = {}
    tmp = tempfile.mkdtemp(prefix='rsvid_')
    run_min_f, run_min_x = 9.0, 9.0
    n = 0
    end_t = max(T[-1], snaps[-1][0])
    times = np.arange(0.0, end_t + 6.01, 0.5)
    fig = plt.figure(figsize=(12.8, 7.2))
    for t_video in times:
        t = min(t_video, end_t)
        fig.clf()
        ax = fig.add_axes([0.02, 0.04, 0.62, 0.92])
        tx = fig.add_axes([0.66, 0.04, 0.33, 0.92])
        tx.axis('off')
        f = [s for s in snaps if s[0] <= t + 1e-6]
        f = f[-1][1] if f else snaps[0][1]
        S = layers_for(f, planner, cache)
        z, info, L, d_obj = S['z'], S['info'], S['L'], S['d_obj']
        g = z['grid']
        ext = (info.ox, info.ox + info.w * info.res, info.oy, info.oy + info.h * info.res)
        rgb = np.full(g.shape + (3,), 0.62)
        rgb[(g >= 0) & (g < 50)] = 1.0
        rgb[g >= 50] = 0.1
        free = (g >= 0) & (g < 50)
        rgb[free & L['pass_ok']] = [1.0, 0.95, 0.6]
        rgb[free & L['hard_ok']] = [0.82, 0.96, 0.82]
        rgb[free & (L['d_occ'] < R.CLEAR_FIXED)] = [0.75, 0.82, 1.0]
        rgb[free & (d_obj < R.CLEAR_FOREIGN)] = [1.0, 0.78, 0.78]
        ax.imshow(rgb, origin='lower', extent=ext, interpolation='nearest')
        fc = np.asarray(z['foreign']).reshape(-1, 2)
        if fc.size:
            ax.plot(fc[:, 0], fc[:, 1], '.', color='red', ms=2)
        if 'legs' in z and len(z['legs']):
            ax.plot(z['legs'][:, 0], z['legs'][:, 1], 'o', mfc='none', mec='blue', ms=6,
                    mew=1.2)
        if 'scan' in z and len(z['scan']):
            sc = z['scan']
            ax.plot(sc[:, 0], sc[:, 1], '.', color='limegreen', ms=1.5)
        for (bx, by, br) in z['blacklist']:
            ax.plot(bx, by, 'x', color='magenta', ms=7, mew=1.5)
        for (bx, by, br) in z['closed']:
            ax.add_patch(plt.Circle((bx, by), br, fill=False, ec='magenta', ls=':', lw=1.2))
        # once the robot has given up its target (nothing left worth seeing), the
        # stale goal / path / tour are no longer drawn
        dropped = (str(z.get('state', '')) == 'COMPLETE'
                   or 'no reachable frontier' in str(z.get('status', '')))
        if 'path' in z and len(z['path']) and not dropped:
            p = z['path']
            ax.plot(p[:, 0], p[:, 1], '-', color='royalblue', lw=1.5)
        if 'tour' in z and len(z['tour']) and not dropped:
            tour = z['tour']
            ax.plot(tour[:, 0], tour[:, 1], ':', color='darkorange', lw=1.0)
            for i, (ux, uy) in enumerate(tour):
                ax.text(ux, uy, str(i + 1), color='darkorange', fontsize=8.5, ha='center',
                        va='center', fontweight='bold',
                        path_effects=[pe.withStroke(linewidth=2.5, foreground='w')])
        if 'goal' in z and np.all(np.isfinite(z['goal'])) and not dropped:
            ax.plot(*z['goal'], marker='*', color='royalblue', ms=14, mec='k')
        pose = z['pose']
        ax.add_patch(robot_box(pose[0], pose[1], pose[2], fc=(0.2, 0.4, 1.0, 0.6), ec='b'))
        # ---- inspector overlay (ground truth)
        for p in fixed:
            ax.add_patch(prim_patch(p, tm, ec=WALL, lw=0.8))
            if p.get('type') != 'box' or min(p.get('sx', 1), p.get('sy', 1)) < 3.0:
                ax.add_patch(prim_zone(p, tm, R.CLEAR_FIXED, ec=WALL, lw=0.6, ls='--'))
        for p in legs:
            ax.add_patch(prim_patch(p, tm, ec=WALL, lw=0.8))
            ax.add_patch(prim_zone(p, tm, R.CLEAR_FIXED, ec=WALL, lw=0.6, ls='--'))
        for p in objs:
            ax.add_patch(prim_patch(p, tm, ec=TOY, lw=1.0))
            ax.add_patch(prim_zone(p, tm, R.CLEAR_FOREIGN, ec=TOY, lw=0.8, ls='--'))
        k = int(np.searchsorted(T, t, side='right')) - 1
        k = max(0, min(k, len(T) - 1))
        ax.plot(gx[:k + 1], gy[:k + 1], '-', color='k', lw=0.8, alpha=0.6)
        ax.add_patch(robot_box(gx[k], gy[k], gyaw[k], fill=False, ec='k', lw=1.2))
        mf, mx = tr['min_foreign'][k], tr['min_fixed'][k]
        run_min_f, run_min_x = min(run_min_f, mf), min(run_min_x, mx)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        broken = run_min_f < R.CLEAR_FOREIGN or run_min_x < R.CLEAR_FIXED
        ax.text(0.01, 0.99, 'GROUND TRUTH, chassis edge to:   toy (>= 0.30)   '
                'wall/furniture (>= 0.10)\n'
                'now                               %.3f m         %.3f m\n'
                'closest so far                    %.3f m         %.3f m\n'
                'rules: %s'
                % (mf, mx, run_min_f, run_min_x, 'BROKEN' if broken else 'kept'),
                transform=ax.transAxes, va='top', fontsize=8, family='monospace',
                color='red' if broken else 'k', bbox=dict(fc='w', alpha=0.8, lw=0))
        status = str(z['state'])
        tx.text(0, 1.0, '%s\nt = %5.1f s   state %s%s' % (
            name, t, status, '  (in narrow lane)' if bool(z.get('in_lane', False)) else ''),
            va='top', fontsize=10, family='monospace')
        tx.text(0, 0.935, 'robot knows: %d object cells, %d spots crossed off, %d lanes closed'
                % (len(fc), len(z['blacklist']), len(z['closed'])), va='top', fontsize=7.5)
        # ---- commentator: newest at the bottom, older lines scroll up and out
        import textwrap
        lines = []
        for te, msg, col in events:
            if te > t_video + 1e-6:
                break
            for j, ln in enumerate(textwrap.wrap(msg, 62)):
                lines.append((('%5.1f  ' % te if j == 0 else '       ') + ln, col))
        lines = lines[-14:]
        fig.text(0.675, 0.86, 'COMMENTARY', fontsize=7.5, fontweight='bold', va='top')
        if t_video > end_t + 0.25:
            ax.text(0.5, 0.5, 'RUN FINISHED', transform=ax.transAxes, ha='center',
                    va='center', fontsize=26, fontweight='bold', color='darkgreen', alpha=0.75,
                    bbox=dict(fc='w', alpha=0.7, lw=0))
        y0 = 0.84
        for j, (ln, col) in enumerate(lines):
            fade = 0.35 + 0.65 * (j + 1) / len(lines)
            fig.text(0.675, y0 - 0.0185 * j, ln, fontsize=7, family='monospace', va='top',
                     color=col, alpha=fade)
        tx.legend(handles=[
            Patch(color=(0.62,) * 3, label='robot map: unknown'),
            Patch(color=(1.0, 0.78, 0.78), label='its 30 cm zone (objects)'),
            Patch(color=(0.75, 0.82, 1.0), label='its 10 cm zone (walls/furniture)'),
            Patch(color=(0.82, 0.96, 0.82), label='centre may stand (any heading)'),
            Patch(color=(1.0, 0.95, 0.6), label='narrow lane (lined up only)'),
            Line2D([], [], marker='.', color='red', ls='', label='remembered object hits'),
            Line2D([], [], marker='o', mfc='none', mec='blue', ls='',
                   label='recognised furniture leg (10 cm)'),
            Line2D([], [], marker='.', color='limegreen', ls='', label='current LiDAR scan'),
            Line2D([], [], color='royalblue', label='planned path'),
            Line2D([], [], marker='*', color='royalblue', mec='k', ls='', ms=10,
                   label='current goal'),
            Line2D([], [], marker='x', color='magenta', ls='', label='spot crossed off'),
            Patch(color=(0.2, 0.4, 1.0, 0.6), label='robot (where it thinks it is)'),
            Line2D([], [], color='darkorange', ls=':', marker='$1$', ms=7,
                   label='planned viewing spots, in order'),
            Patch(fill=False, ec='k', lw=1.2, label='[truth] robot + trail'),
            Patch(fill=False, ec=TOY, lw=1.0, label='[truth] loose object'),
            Line2D([], [], color=TOY, ls='--', lw=0.8, label='[truth] 30 cm limit'),
            Patch(fill=False, ec=WALL, lw=0.8, label='[truth] wall / furniture'),
            Line2D([], [], color=WALL, ls='--', lw=0.6, label='[truth] 10 cm limit'),
        ], loc='lower left', fontsize=6, frameon=False, ncol=2, columnspacing=0.8,
            handlelength=1.5)
        # ---- speed panel: true speed and turn rate, last 30 s
        k0 = int(np.searchsorted(T, t - 30.0))
        sl = slice(k0, k + 1)
        line = 'speed %5.2f m/s   turn %+5.2f rad/s' % (V[k], W[k])
        if VC is not None:
            line += '\nexplorer asked %4.2f m/s, safety allowed %4.2f m/s' % (VR[k], VC[k])
            if VR[k] > VC[k] + 0.01:
                line += '\n-> SLOWED by the safety filter (close to something)'
        fig.text(0.675, 0.575, line, fontsize=8.5, family='monospace', va='top',
                 color='firebrick' if (VC is not None and VR[k] > VC[k] + 0.01) else 'k')
        av = fig.add_axes([0.71, 0.41, 0.26, 0.08])
        aw = fig.add_axes([0.71, 0.31, 0.26, 0.08])
        for axx in (av, aw):
            axx.set_xlim(max(0.0, t - 30.0), max(30.0, t))
            axx.tick_params(labelsize=7)
            axx.grid(alpha=0.3)
        av.plot(T[sl], V[sl], color='royalblue', lw=1.2, label='true')
        if VC is not None:
            av.plot(T[sl], VC[sl], color='k', lw=0.8, ls='--', label='allowed')
            av.plot(T[sl], VR[sl], color='grey', lw=0.8, ls=':', label='asked')
        av.set_ylim(-0.25, 0.25)
        av.set_ylabel('m/s', fontsize=7)
        av.set_xticklabels([])
        av.legend(fontsize=6, loc='lower right', ncol=3, frameon=False, handlelength=1.2,
                  columnspacing=0.6)
        aw.plot(T[sl], W[sl], color='darkorange', lw=1.2)
        if WC is not None:
            aw.plot(T[sl], WC[sl], color='k', lw=0.8, ls='--')
        aw.set_ylim(-1.2, 1.2)
        aw.set_ylabel('rad/s', fontsize=7)
        aw.set_xlabel('time (s)', fontsize=7)
        fig.savefig(os.path.join(tmp, 'f%05d.png' % n), dpi=a.dpi)
        n += 1
    plt.close(fig)
    ok = False
    ff = shutil.which('ffmpeg')
    if ff is None:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:   # noqa: BLE001
            ff = None
    if ff:
        cmd = [ff, '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i',
               os.path.join(tmp, 'f%05d.png'), '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
               '-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', out]
        ok = subprocess.call(cmd) == 0
    if not ok:
        from PIL import Image
        out = os.path.splitext(out)[0] + '.gif'
        frames = [Image.open(os.path.join(tmp, 'f%05d.png' % i)).convert('P')
                  for i in range(n)]
        frames[0].save(out, save_all=True, append_images=frames[1:],
                       duration=int(1000 / a.fps), loop=0)
        print('(no ffmpeg found: wrote a GIF; `sudo apt install ffmpeg` for MP4)')
    shutil.rmtree(tmp, ignore_errors=True)
    print('wrote', out, '(%d frames)' % n)
    return 0


if __name__ == '__main__':
    sys.exit(main())
