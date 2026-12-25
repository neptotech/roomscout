"""Top-down picture of the four generated rooms for one seed (no simulation).

    python3 test/preview_rooms.py 42            # writes rooms_seed42.png
    python3 test/preview_rooms.py 7 -o out.png
"""
import argparse
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from roomscout_autonomy import world_gen  # noqa: E402
from roomscout_autonomy.core import robot as R  # noqa: E402

ROOMS = ['living_room', 'bedroom', 'kitchen', 'baby_room']
STYLE = {'fixed': ('#8a8a8a', '#444444'), 'foreign': ('#e8762b', '#a33c00'),
         'floor': ('#cfe8cf', '#cfe8cf')}


def draw_prim(ax, p, face, edge, z=2):
    if p['type'] == 'box':
        c, s = math.cos(p['yaw']), math.sin(p['yaw'])
        hx, hy = p['sx'] / 2, p['sy'] / 2
        pts = [(p['x'] + c * dx - s * dy, p['y'] + s * dx + c * dy)
               for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
        ax.add_patch(mp.Polygon(pts, closed=True, fc=face, ec=edge, lw=0.6, zorder=z))
    else:
        ax.add_patch(mp.Circle((p['x'], p['y']), p['r'], fc=face, ec=edge, lw=0.6, zorder=z))


def draw_room(ax, m):
    for e in m['entities']:
        cls = e['cls']
        for p in e['prims']:
            face, edge = STYLE[cls]
            if cls == 'fixed' and p['z0'] > 0.2:
                face = '#dcdcdc'       # table tops and seats above the robot: light
            draw_prim(ax, p, face, edge, z=1 if cls == 'floor' else 2)
        if cls == 'foreign':
            p = e['prims'][0]
            ax.text(p['x'], p['y'] + 0.18, e['name'].rsplit('_', 1)[0], fontsize=6,
                    ha='center', color='#a33c00', zorder=4)
    s = m['spawn']
    ax.add_patch(mp.Circle((s['x'], s['y']), R.SWEEP_RADIUS, fc='none', ec='#1060d0', lw=1.2,
                           zorder=3))
    ax.arrow(s['x'], s['y'], 0.25 * math.cos(s['yaw']), 0.25 * math.sin(s['yaw']),
             width=0.02, color='#1060d0', zorder=3)
    n = sum(1 for e in m['entities'] if e['cls'] == 'foreign')
    ax.set_title('%s  seed %d  (%.1f x %.1f m, %d floor objects)'
                 % (m['world'], m['seed'], m['W'], m['L'], n), fontsize=9)
    ax.set_aspect('equal')
    ax.set_xlim(-0.4, m['W'] + 0.4)
    ax.set_ylim(-0.4, m['L'] + 0.4)
    ax.grid(alpha=0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seed', type=int, nargs='?', default=42)
    ap.add_argument('-o', default=None)
    a = ap.parse_args()
    fig, axs = plt.subplots(2, 2, figsize=(12, 11))
    for ax, w in zip(axs.ravel(), ROOMS):
        draw_room(ax, world_gen.generate(w, a.seed))
    fig.suptitle('RoomScout rooms, seed %d   (grey: walls/furniture, orange: loose objects, '
                 'blue: robot start)' % a.seed, fontsize=10)
    fig.tight_layout()
    out = a.o or 'rooms_seed%d.png' % a.seed
    fig.savefig(out, dpi=90)
    print('wrote', out)


if __name__ == '__main__':
    main()
