"""Regression: the kitchen seed 1 gap (stool legs vs ball_3) from real Gazebo scans. Ground
truth leaves ~3.7 cm to spare; following the 5 cm grid path measures it negative, the best
straight line must find it >= 0.
"""
import math
import os

import numpy as np

from roomscout_autonomy.core.safety_filter import straight_crossing

DATA = os.path.join(os.path.dirname(__file__), 'data', 'kitchen1_gate.npz')


def test_kitchen1_gate_straight_line_fits():
    d = np.load(DATA)
    lane = [tuple(p) for p in d['lane']]
    margins = []
    for i in range(len(d['poses'])):
        x, y, th = d['poses'][i]
        sc = d['scan_%d' % i]
        c, s = math.cos(th), math.sin(th)
        px, py = sc[:, 0] - x, sc[:, 1] - y
        r = straight_crossing(lane, (x, y, th), c * px + s * py, -s * px + c * py, sc[:, 2] > 0.5)
        assert r is not None, 'gap lane must count as straight'
        margins.append(r[0])
    assert np.median(margins) >= 0.0


def test_living1_return_gate_has_room_off_the_grid_line():
    """Living room seed 1 (Gazebo): on the way back out of a pocket the robot followed the grid
    cells 5 cm too close to a toy truck and stalled.
    """
    d = np.load(os.path.join(os.path.dirname(__file__), 'data', 'living1_return_gate.npz'))
    lane = [tuple(p) for p in d['lane']]
    for i in range(len(d['poses'])):
        x, y, th = d['poses'][i]
        sc = d['scan_%d' % i]
        c, s = math.cos(th), math.sin(th)
        px, py = sc[:, 0] - x, sc[:, 1] - y
        r = straight_crossing(lane, (x, y, th), c * px + s * py, -s * px + c * py, sc[:, 2] > 0.5)
        assert r is not None and r[0] >= 0.03
