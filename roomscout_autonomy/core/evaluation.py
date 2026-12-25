"""Ground-truth evaluation helpers. Used ONLY by the clearance logger and the offline test
bench, never by the nodes that drive the robot.
"""
import math

import numpy as np
from scipy import ndimage

from . import geom2d
from . import robot as R


def rasterize(prims, xs, ys, only_below=None):
    X, Y = np.meshgrid(xs, ys)
    m = np.zeros(X.shape, bool)
    for p in prims:
        if only_below is not None and p['z0'] > only_below:
            continue
        if p['type'] == 'box':
            c, s = math.cos(p.get('yaw', 0.0)), math.sin(p.get('yaw', 0.0))
            qx = c * (X - p['x']) + s * (Y - p['y'])
            qy = -s * (X - p['x']) + c * (Y - p['y'])
            m |= (np.abs(qx) <= p['sx'] / 2) & (np.abs(qy) <= p['sy'] / 2)
        else:
            m |= np.hypot(X - p['x'], Y - p['y']) <= p['r']
    return m


def reachable_floor(manifest, x0, y0, w, h, res):
    """Floor cells (world frame grid) the robot could legally see up close: free floor within
    0.6 m of positions the robot centre may occupy while keeping the 10 cm / 30 cm rules,
    connected to the spawn point.
    """
    xs = x0 + (np.arange(w) + 0.5) * res
    ys = y0 + (np.arange(h) + 0.5) * res
    fixed = [p for e in manifest['entities'] if e['cls'] == 'fixed' for p in e['prims']]
    foreign = [p for e in manifest['entities'] if e['cls'] == 'foreign' for p in e['prims']]
    m_fix = rasterize(fixed, xs, ys, only_below=geom2d.ROBOT_HEIGHT)
    m_obj = rasterize(foreign, xs, ys)
    far = np.full(m_fix.shape, 99.0)
    d_fix = ndimage.distance_transform_edt(~m_fix) * res if m_fix.any() else far
    d_obj = ndimage.distance_transform_edt(~m_obj) * res if m_obj.any() else far
    ok = (d_fix >= R.SWEEP_RADIUS + R.CLEAR_FIXED) & (d_obj >= R.SWEEP_RADIUS + R.CLEAR_FOREIGN)
    sp = manifest['spawn']
    lab, _ = ndimage.label(ok)
    r = int((sp['y'] - y0) / res)
    c = int((sp['x'] - x0) / res)
    k = lab[r, c] if (0 <= r < h and 0 <= c < w) else 0
    reach = (lab == k) if k else ok
    if not reach.any():
        return np.zeros(m_fix.shape, bool)
    # only floor inside the room: connected to the spawn without crossing walls
    inside, _ = ndimage.label(~m_fix)
    ki = inside[r, c] if (0 <= r < h and 0 <= c < w) else 0
    room = (inside == ki) if ki else ~m_fix
    return room & ~m_obj & (ndimage.distance_transform_edt(~reach) * res <= 0.6)


def room_floor(manifest, x0, y0, w, h, res):
    """ALL free floor of the room (inside the walls, not under furniture or objects), whether or
    not the robot is allowed to get close to it.
    """
    xs = x0 + (np.arange(w) + 0.5) * res
    ys = y0 + (np.arange(h) + 0.5) * res
    fixed = [p for e in manifest['entities'] if e['cls'] == 'fixed' for p in e['prims']]
    foreign = [p for e in manifest['entities'] if e['cls'] == 'foreign' for p in e['prims']]
    m_fix = rasterize(fixed, xs, ys, only_below=geom2d.ROBOT_HEIGHT)
    m_obj = rasterize(foreign, xs, ys)
    sp = manifest['spawn']
    r = int((sp['y'] - y0) / res)
    c = int((sp['x'] - x0) / res)
    inside, _ = ndimage.label(~m_fix)
    ki = inside[r, c] if (0 <= r < h and 0 <= c < w) else 0
    room = (inside == ki) if ki else ~m_fix
    return room & ~m_obj


def floor_coverage(manifest, grid_world, x0, y0, res):
    """Share of ALL room floor that is mapped (stricter than true_coverage)."""
    h, w = grid_world.shape
    floor = room_floor(manifest, x0, y0, w, h, res)
    seen = (grid_world >= 0) & (grid_world < 50)
    return float((floor & seen).sum()) / max(1, int(floor.sum()))


def interior_coverage(manifest, grid_world, x0, y0, res, rim=0.075):
    """Share of the room floor that is more than `rim` from any wall, furniture or object and is
    mapped.
    """
    h, w = grid_world.shape
    xs = x0 + (np.arange(w) + 0.5) * res
    ys = y0 + (np.arange(h) + 0.5) * res
    prims = [p for e in manifest['entities'] if e['cls'] in ('fixed', 'foreign')
             for p in e['prims']]
    solid = rasterize(prims, xs, ys, only_below=geom2d.ROBOT_HEIGHT)
    floor = room_floor(manifest, x0, y0, w, h, res)
    floor &= ndimage.distance_transform_edt(~solid) * res > rim
    seen = (grid_world >= 0) & (grid_world < 50)
    return float((floor & seen).sum()) / max(1, int(floor.sum())), \
        float((floor & ~seen).sum()) * res * res


def true_coverage(manifest, grid_world, x0, y0, res):
    """grid_world: occupancy grid (-1/0/100) already expressed in world frame."""
    h, w = grid_world.shape
    floor = reachable_floor(manifest, x0, y0, w, h, res)
    seen = (grid_world >= 0) & (grid_world < 50)
    return float((floor & seen).sum()) / max(1, int(floor.sum()))


def map_to_world_grid(data, width, height, res, ox, oy, spawn, out_res=0.05, margin=1.0,
                      bounds=None):
    """Resample a SLAM grid (map frame = robot start pose) into a world-frame grid."""
    g = np.asarray(data, dtype=np.int16).reshape(height, width)
    if bounds is None:
        raise ValueError('bounds needed')
    x0, y0, x1, y1 = bounds
    x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
    W = int(math.ceil((x1 - x0) / out_res))
    H = int(math.ceil((y1 - y0) / out_res))
    xs = x0 + (np.arange(W) + 0.5) * out_res
    ys = y0 + (np.arange(H) + 0.5) * out_res
    X, Y = np.meshgrid(xs, ys)
    c, s = math.cos(spawn['yaw']), math.sin(spawn['yaw'])
    dx, dy = X - spawn['x'], Y - spawn['y']
    mx = c * dx + s * dy
    my = -s * dx + c * dy
    ci = np.floor((mx - ox) / res).astype(int)
    ri = np.floor((my - oy) / res).astype(int)
    ok = (ci >= 0) & (ci < width) & (ri >= 0) & (ri < height)
    out = np.full((H, W), -1, dtype=np.int16)
    out[ok] = g[ri[ok], ci[ok]]
    return out, x0, y0
