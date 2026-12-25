#!/usr/bin/env python3
"""Where COULD the robot go, and what COULD it have seen, under the rules?
Draws, on the true room geometry of each run:

  red ring    30 cm zone around every loose object (chassis edge may not enter)
  blue ring   10 cm zone around walls / furniture legs
  green line  edge of the area the robot CENTRE can reach from its start while
              keeping the rules + the safety filter's 2.5 cm buffer, driving
              lined up (centre >= half-width 9.2 cm + rule + buffer from things)
  lime dashed the same with the rules exactly (no buffer): only reachable in
              theory, with zero room for noise
  red fill    floor the run never mapped that IS visible (straight line of sight,
              LiDAR height) from somewhere inside the green area = a real miss
  orange fill floor never mapped that no legal position can see
  black line  the path driven

    python3 test/reach_report.py ~/roomscout_maps/<run> [...] -o reach.png
Ground truth is used here only for evaluation, never by the robot.
"""
import argparse
import math
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_run import load_run  # noqa: E402
from roomscout_autonomy.core import evaluation, geom2d  # noqa: E402
from roomscout_autonomy.core import robot as R  # noqa: E402

RES = 0.05
BUF = 0.025          # safety-filter buffer used by the robot
HALF_W = max(abs(R.FOOT_YMIN), abs(R.FOOT_YMAX))


def zones(r):
    man, gw = r['man'], r['gw']
    h, w = gw.shape
    xs = r['x0'] + (np.arange(w) + 0.5) * RES
    ys = r['y0'] + (np.arange(h) + 0.5) * RES
    fixed = [p for e in man['entities'] if e['cls'] == 'fixed' for p in e['prims']]
    obj = [p for e in man['entities'] if e['cls'] == 'foreign' for p in e['prims']]
    m_fix = evaluation.rasterize(fixed, xs, ys, only_below=geom2d.ROBOT_HEIGHT)
    m_obj = evaluation.rasterize(obj, xs, ys)
    # what blocks the LiDAR beam (at its mount height)
    sight = [p for p in fixed if p['z0'] <= R.LIDAR_Z <= p.get('z1', 9)]
    m_sight = evaluation.rasterize(sight, xs, ys) | m_obj
    d_fix = ndimage.distance_transform_edt(~m_fix) * RES
    d_obj = ndimage.distance_transform_edt(~m_obj) * RES if m_obj.any() else np.full(
        m_fix.shape, 99.0)
    sp = man['spawn']
    rs, cs = int((sp['y'] - r['y0']) / RES), int((sp['x'] - r['x0']) / RES)

    def reach(extra):
        ok = (d_fix >= HALF_W + R.CLEAR_FIXED + extra) & \
             (d_obj >= HALF_W + R.CLEAR_FOREIGN + extra)
        lab, _ = ndimage.label(ok)
        k = lab[rs, cs]
        if k == 0:           # start cell itself marginal: take the nearest component
            dd = ndimage.distance_transform_edt(lab == 0, return_indices=True)[1]
            k = lab[dd[0][rs, cs], dd[1][rs, cs]]
        return lab == k
    reach_buf = reach(BUF + 0.005)
    reach_exact = reach(0.0)
    return dict(xs=xs, ys=ys, m_fix=m_fix, m_obj=m_obj, m_sight=m_sight, d_fix=d_fix,
                d_obj=d_obj, reach_buf=reach_buf, reach_exact=reach_exact)


def visible_from(region, block, rng=8.0, n_rays=720, stride=2):
    h, w = block.shape
    rr, cc = np.nonzero(region)
    keep = (rr % stride == 0) & (cc % stride == 0)
    rr, cc = rr[keep], cc[keep]
    vis = np.zeros(block.shape, bool)
    ang = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    steps = np.arange(1, int(rng / (RES * 0.5)) + 1) * 0.5
    dr = np.rint(np.outer(np.sin(ang), steps)).astype(int)
    dc = np.rint(np.outer(np.cos(ang), steps)).astype(int)
    for i0 in range(0, len(rr), 24):
        r = rr[i0:i0 + 24, None, None] + dr[None]
        c = cc[i0:i0 + 24, None, None] + dc[None]
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        r = np.clip(r, 0, h - 1)
        c = np.clip(c, 0, w - 1)
        hit = block[r, c] | ~inside
        alive = np.cumsum(hit, axis=2) == 0
        vis[r[alive], c[alive]] = True
    return vis


def draw(ax, r, z):
    gw = r['gw']
    unseen = r['allf'] & (gw != 0)
    vis = visible_from(z['reach_buf'], z['m_sight'])
    miss = unseen & vis
    blind = unseen & ~vis
    rgb = np.full(gw.shape + (3,), 0.55)
    rgb[r['allf']] = 1.0
    rgb[miss] = [1.0, 0.35, 0.35]
    rgb[blind] = [1.0, 0.75, 0.3]
    seen_floor = r['allf'] & ~unseen
    rgb[(z['d_obj'] > 0) & (z['d_obj'] < R.CLEAR_FOREIGN) & seen_floor] = [1.0, 0.88, 0.88]
    rgb[(z['d_fix'] > 0) & (z['d_fix'] < R.CLEAR_FIXED) & seen_floor] = [0.85, 0.9, 1.0]
    rgb[z['m_fix']] = [0.3, 0.33, 0.4]
    rgb[z['m_obj']] = [0.85, 0.1, 0.1]
    ext = (z['xs'][0] - RES / 2, z['xs'][-1] + RES / 2,
           z['ys'][0] - RES / 2, z['ys'][-1] + RES / 2)
    ax.imshow(rgb, origin='lower', extent=ext, interpolation='nearest')
    X, Y = np.meshgrid(z['xs'], z['ys'])
    ax.contour(X, Y, z['m_obj'].astype(float), [0.5], colors='darkred', linewidths=0.6)
    ax.contour(X, Y, z['d_obj'], [R.CLEAR_FOREIGN], colors='red', linewidths=0.8)
    ax.contour(X, Y, z['d_fix'], [R.CLEAR_FIXED], colors='royalblue', linewidths=0.8)
    ax.contour(X, Y, z['reach_exact'].astype(float), [0.5], colors='lime',
               linewidths=1.0, linestyles='dashed')
    ax.contour(X, Y, z['reach_buf'].astype(float), [0.5], colors='green', linewidths=1.6)
    ax.plot(r['P'][:, 0], r['P'][:, 1], 'k-', lw=1.0)
    ax.plot(*r['P'][0], 'go', ms=7)
    ax.plot(*r['P'][-1], 'ks', ms=6)
    a = RES * RES
    ax.set_title('%s\nmissed (seeable) %.2f m²   not seeable %.2f m²   '
                 'robot-centre area %.1f m²'
                 % (r['name'], miss.sum() * a, blind.sum() * a, z['reach_buf'].sum() * a),
                 fontsize=8)
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(math.floor(ext[0]), ext[1] + 0.01, 0.5), minor=True)
    ax.grid(which='both', alpha=0.25)
    return miss.sum() * a, blind.sum() * a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('-o', default='reach.png')
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    n = len(a.runs)
    cols = min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(8 * cols, 7.5 * rows), squeeze=False)
    for ax, d in zip(axs.ravel(), a.runs):
        r = load_run(d.rstrip('/'))
        m, b = draw(ax, r, zones(r))
        print('%s missed_seeable_m2=%.2f not_seeable_m2=%.2f' % (r['name'], m, b))
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    fig.legend(handles=[
        Patch(color=[0.85, 0.1, 0.1], label='loose object'),
        Patch(color=[0.3, 0.33, 0.4], label='wall / furniture (at robot height)'),
        Line2D([], [], color='red', label='30 cm from object'),
        Line2D([], [], color='royalblue', label='10 cm from wall/furniture'),
        Line2D([], [], color='green', lw=2,
               label='robot CENTRE can reach (rules + 2.5 cm buffer)'),
        Line2D([], [], color='lime', ls='--', label='... with rules exactly, zero buffer'),
        Patch(color=[1.0, 0.35, 0.35], label='unmapped, visible from reachable area (miss)'),
        Patch(color=[1.0, 0.75, 0.3], label='unmapped, not visible from anywhere legal'),
        Line2D([], [], color='k', label='path driven'),
    ], loc='lower center', ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(a.o, dpi=90, bbox_inches='tight')
    print('wrote', a.o)


if __name__ == '__main__':
    main()
