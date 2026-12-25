"""Furniture-leg recognition: legs of stools/chairs/tables (10 cm rule) vs
thin loose objects such as bottles (30 cm rule)."""
import numpy as np

from roomscout_autonomy.core.perception import furniture_legs


def _post(x, y, rng, n=3):
    # remembered hit cells of a 2.5-4 cm post: 1-3 cell means within ~1.5 cm
    return [(x + rng.normal(0, 0.008), y + rng.normal(0, 0.008)) for _ in range(n)]


def test_stool_legs_found():
    rng = np.random.default_rng(1)
    pts = []
    for (x, y) in [(1.0, 1.0), (1.17, 1.0), (1.0, 1.17), (1.17, 1.17)]:
        pts += _post(x, y, rng)
    assert len(furniture_legs(pts)) >= 3


def test_three_legs_fourth_hidden():
    rng = np.random.default_rng(2)
    pts = []
    for (x, y) in [(2.0, 1.0), (2.4, 1.0), (2.0, 1.4)]:
        pts += _post(x, y, rng)
    assert len(furniture_legs(pts, is_free=lambda x, y: False)) == 3


def test_three_bottles_at_right_angle_on_open_floor_are_not_legs():
    rng = np.random.default_rng(3)
    pts = []
    for (x, y) in [(2.0, 1.0), (2.45, 1.0), (2.0, 1.45)]:
        pts += _post(x, y, rng)
    # the 4th corner is mapped as clear floor: no furniture there
    assert len(furniture_legs(pts, is_free=lambda x, y: True)) == 0


def test_wide_objects_are_never_legs():
    rng = np.random.default_rng(4)
    pts = []
    for (x, y) in [(1.0, 1.0), (1.4, 1.0), (1.0, 1.4), (1.4, 1.4)]:
        a = rng.uniform(0, 2 * np.pi, 8)            # 8 cm-wide object: spread cells
        pts += list(zip(x + 0.06 * np.cos(a), y + 0.06 * np.sin(a)))
    assert len(furniture_legs(pts)) == 0
