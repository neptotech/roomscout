"""Regression: a loose object near furniture must not be merged into it."""
import math
import os

import numpy as np

from roomscout_autonomy.core.perception import StructureLookup

HERE = os.path.dirname(os.path.abspath(__file__))


def test_boot_next_to_island_stays_foreign():
    d = np.load(os.path.join(HERE, 'data', 'kitchen42_boot_near_island.npz'),
                allow_pickle=True)
    g = d['grid']
    h, w = g.shape
    s = StructureLookup()
    s.update(g.ravel(), float(d['res']), float(d['ox']), float(d['oy']), w, h)
    # boot_3 at world (1.546, 1.193); map frame = robot start (1.20, 3.65, -2.18)
    c0, s0 = math.cos(-2.18), math.sin(-2.18)
    dx, dy = 1.5456 - 1.20, 1.1928 - 3.65
    bx, by = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
    sc = d['scan']
    near = np.hypot(sc[:, 0] - bx, sc[:, 1] - by) < 0.25
    assert near.sum() > 10
    assert not s.contains(sc[near, 0], sc[near, 1]).any()
    # the island and walls are still structure
    assert s.mask.sum() > 500
