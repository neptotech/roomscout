"""Regression: the bed lane in the bedroom (seed 42) must be rejected by the look-before-
entering check.
"""
import glob
import math
import os

import numpy as np

from roomscout_autonomy.core import robot as R
from roomscout_autonomy.core.explorer_core import ExplorerCore
from roomscout_autonomy.core.perception import smooth_ranges
from roomscout_autonomy.core.safety_filter import lane_margin

HERE = os.path.dirname(os.path.abspath(__file__))


def _scan_base(d):
    """Snapshot scan points (map frame) -> smoothed points in the base frame."""
    x, y, th = d['pose']
    sc = d['scan']
    lx, ly = x + math.cos(th) * R.LIDAR_X, y + math.sin(th) * R.LIDAR_X
    a = (np.arctan2(sc[:, 1] - ly, sc[:, 0] - lx) - th + np.pi) % (2 * np.pi) - np.pi
    inc = 2 * np.pi / 360
    idx = np.round((a + np.pi) / inc).astype(int) % 360
    ranges = np.full(360, np.inf)
    fm = np.zeros(360, bool)
    ranges[idx] = np.hypot(sc[:, 0] - lx, sc[:, 1] - ly)
    fm[idx] = sc[:, 2] > 0.5
    valid = np.isfinite(ranges)
    with np.errstate(all='ignore'):
        rs = np.where(valid, smooth_ranges(np.where(valid, ranges, 0.0), valid), ranges)
    ang = -np.pi + np.arange(360) * inc
    return (rs * np.cos(ang) + R.LIDAR_X)[valid], (rs * np.sin(ang) + R.LIDAR_Y)[valid], \
        fm[valid]


def test_bed_lane_rejected():
    files = sorted(glob.glob(os.path.join(HERE, 'data', 'bedroom42_lane_probe_*.npz')))
    assert len(files) == 4
    margins = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        nar = np.array(d['narrow'])
        path = d['path']
        k = np.where(nar)[0]
        lane = [tuple(p) for p in path[max(k[0] - 1, 0):min(k[-1] + 1, len(path) - 1) + 1]]
        px, py, fm = _scan_base(d)
        margins.append(lane_margin(lane, tuple(d['pose']), px, py, fm))
    assert float(np.median(margins)) < ExplorerCore().p['probe_min_margin']
