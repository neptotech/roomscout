"""Unit tests for the ROS-independent core (run with `colcon test` or pytest)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from roomscout_autonomy import world_gen  # noqa: E402
from roomscout_autonomy.core import geom2d, robot as R  # noqa: E402
from roomscout_autonomy.core.perception import (LABEL_FIXED, LABEL_FOREIGN,  # noqa: E402
                                                ScanClassifier, structure_mask)
from roomscout_autonomy.core.safety_filter import SafetyFilter  # noqa: E402


def ray_scan(shapes, n=360, rmax=8.0):
    """Tiny ray caster: shapes = list of ('circle', x, y, r) or ('seg', x0, y0, x1, y1)."""
    out = np.full(n, np.inf)
    for i in range(n):
        a = 2 * math.pi * i / n
        dx, dy = math.cos(a), math.sin(a)
        for s in shapes:
            if s[0] == 'circle':
                _, cx, cy, r = s
                b = -(cx * dx + cy * dy)
                c = cx * cx + cy * cy - r * r
                disc = b * b - c
                if disc >= 0:
                    t = -b - math.sqrt(disc)
                    if 0 < t < out[i]:
                        out[i] = t
            else:
                _, x0, y0, x1, y1 = s
                ex, ey = x1 - x0, y1 - y0
                den = dx * ey - dy * ex
                if abs(den) < 1e-12:
                    continue
                t = (x0 * ey - y0 * ex) / den
                u = (x0 * dy - y0 * dx) / den
                if t > 0 and 0 <= u <= 1 and t < out[i]:
                    out[i] = t
    out[out > rmax] = np.inf
    return out


def room(w=4.0):
    h = w / 2
    return [('seg', -h, -h, h, -h), ('seg', h, -h, h, h), ('seg', h, h, -h, h),
            ('seg', -h, h, -h, -h)]


def test_classifier_toy_is_foreign_wall_is_fixed():
    scan = ray_scan(room() + [('circle', 1.0, 0.0, 0.1)])
    labels, xs, ys, _ = ScanClassifier().classify(scan, 0.0, 2 * math.pi / 360, 0.12, 8.0)
    toy = np.hypot(xs - 1.0, ys) < 0.2
    assert toy.any() and (labels[toy] == LABEL_FOREIGN).all()
    wall = np.abs(np.abs(xs) - 2.0) < 0.02
    assert (labels[wall & ~toy] == LABEL_FIXED).all()


def test_safety_filter_stops_before_30cm():
    f = SafetyFilter()
    # foreign point 0.33 m ahead of the chassis front edge
    px = np.array([R.FOOT_XMAX + 0.33])
    py = np.array([0.0])
    v, w, state, _ = f.filter(px, py, np.array([True]), 0.2, 0.0)
    assert v < 0.2   # slowed or stopped
    # simulate driving: never closer than the stop limit
    x = 0.0
    for _ in range(100):
        v, w, state, _ = f.filter(px - x, py, np.array([True]), 0.2, 0.0)
        x += v * 0.1
    gap = (px[0] - x) - R.FOOT_XMAX
    assert gap >= R.CLEAR_FOREIGN


def test_safety_filter_allows_backing_away():
    f = SafetyFilter()
    px = np.array([R.FOOT_XMAX + 0.05])   # already too close (wall)
    v, w, state, _ = f.filter(px, np.array([0.0]), np.array([False]), -0.1, 0.0)
    assert v < 0.0


@pytest.mark.parametrize('world', ['living_room', 'bedroom', 'kitchen', 'baby_room'])
def test_world_generation_rules(world):
    for seed in (1, 2, 3):
        m = world_gen.generate(world, seed)
        lo, hi = {'living_room': (4, 6), 'bedroom': (5, 8), 'kitchen': (4, 6),
                  'baby_room': (10, 15)}[world]
        objs = [e for e in m['entities'] if e['cls'] == 'foreign']
        assert lo <= len(objs) <= hi
        for e in objs:   # every floor object rises >= 5 cm above the LiDAR beam
            assert max(p['z1'] for p in e['prims']) >= R.LIDAR_Z + 0.05
        # robot does not start touching anything
        poly = R.footprint_polygon(m['spawn']['x'], m['spawn']['y'], m['spawn']['yaw'])
        for e in m['entities']:
            for p in e['prims']:
                d = geom2d.robot_prim_distance(poly, p)
                assert d is None or d > 0.2
    a, b = world_gen.generate(world, 5), world_gen.generate(world, 5)
    assert a == b   # same seed -> same world


def test_structure_mask_keeps_small_blobs_out():
    g = np.zeros((60, 60), dtype=np.int16)
    g[5, 5:55] = 100          # 2.5 m wall
    g[30:33, 30:33] = 100     # 15 cm toy
    m = structure_mask(g.ravel(), 60, 60, 0.05)
    assert m[5, 20] and not m[31, 31]


def test_structure_mask_object_near_noisy_wall():
    g = np.zeros((60, 60), dtype=np.int16)
    g[10:13, 5:55] = 100          # thick (noisy) wall, rows 10-12
    g[17:20, 30:33] = 100         # toy ~0.2 m from the wall surface
    m = structure_mask(g.ravel(), 60, 60, 0.05)
    assert m[11, 20] and not m[18, 31]


def test_offline_sim_bedroom_is_safe():
    import sim2d
    r = sim2d.run('bedroom', 42, time_limit=300)
    assert r['collided'] is None
    assert r['min_foreign'] >= R.CLEAR_FOREIGN
    assert r['min_fixed'] >= R.CLEAR_FIXED
    assert r['state'] == 'COMPLETE'
