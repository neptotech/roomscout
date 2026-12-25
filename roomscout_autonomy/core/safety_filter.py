"""Velocity safety filter: predicts the chassis footprint a short time ahead
and scales the command down until the predicted clearance to every scan
point stays above its limit (foreign points: 30 cm, fixed points: 10 cm,
plus a small margin). If the robot is already closer than allowed, only
commands that do not reduce clearance are let through, so it can back out.
"""
import math

import numpy as np

from . import robot as R


def footprint_distance(px, py):
    """Distance from points (base frame) to the chassis rectangle (0 inside)."""
    dx = np.maximum(np.maximum(R.FOOT_XMIN - px, px - R.FOOT_XMAX), 0.0)
    dy = np.maximum(np.maximum(R.FOOT_YMIN - py, py - R.FOOT_YMAX), 0.0)
    return np.hypot(dx, dy)


def predict(v, w, horizon, dt):
    poses = []
    x = y = th = 0.0
    t = 0.0
    while t < horizon - 1e-9:
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += w * dt
        t += dt
        poses.append((x, y, th))
    return poses


class SafetyFilter:
    def __init__(self, stop_fixed=R.CLEAR_FIXED + 0.025,
                 stop_foreign=R.CLEAR_FOREIGN + 0.025,
                 slow_band=0.15, horizon=0.8, dt=0.1, consider_radius=1.5):
        self.stop_fixed = stop_fixed
        self.stop_foreign = stop_foreign
        self.slow_band = slow_band
        self.horizon = horizon
        self.dt = dt
        self.consider_radius = consider_radius

    def margins(self, px, py, thr, v, w):
        """(margin_now, min margin along predicted trajectory)."""
        m0 = float(np.min(footprint_distance(px, py) - thr)) if px.size else 10.0
        mt = m0
        for (x, y, th) in predict(v, w, self.horizon, self.dt):
            c, s = math.cos(th), math.sin(th)
            qx = c * (px - x) + s * (py - y)
            qy = -s * (px - x) + c * (py - y)
            m = float(np.min(footprint_distance(qx, qy) - thr)) if px.size else 10.0
            mt = min(mt, m)
        return m0, mt

    def prepare(self, px, py, foreign_mask):
        px = np.asarray(px, float)
        py = np.asarray(py, float)
        keep = np.hypot(px, py) < self.consider_radius
        px, py = px[keep], py[keep]
        fm = np.asarray(foreign_mask, bool)[keep]
        thr = np.where(fm, self.stop_foreign, self.stop_fixed)
        return px, py, thr

    def filter(self, px, py, foreign_mask, v, w):
        """Return (v, w, state, clearance_margin)."""
        px, py, thr = self.prepare(px, py, foreign_mask)
        if abs(v) < 1e-4 and abs(w) < 1e-4:
            m0, _ = self.margins(px, py, thr, 0.0, 0.0)
            return 0.0, 0.0, 'IDLE', m0
        for s in (1.0, 0.75, 0.5, 0.3, 0.15):
            m0, mt = self.margins(px, py, thr, v * s, w * s)
            # inside the stop zone: no move may reduce the predicted clearance at
            # all (any tolerance here would let noise ratchet the robot closer)
            ok = (mt >= 0.0) if m0 >= 0.0 else (mt >= m0)
            if ok:
                vs, ws = v * s, w * s
                state = 'OK' if s == 1.0 else 'LIMITED'
                if mt < m0 - 1e-4 and m0 < self.slow_band:
                    # approaching something: slow down smoothly
                    k = max(0.3, m0 / self.slow_band)
                    vs *= k
                    ws *= max(k, 0.5)
                    state = 'SLOW'
                return vs, ws, state, m0
        m0, _ = self.margins(px, py, thr, 0.0, 0.0)
        return 0.0, 0.0, 'STOP', m0

    def best_escape(self, px, py, foreign_mask):
        """Pick a short motion that increases clearance the most (recovery)."""
        px, py, thr = self.prepare(px, py, foreign_mask)
        best, best_m = (0.0, 0.0), -1e9
        for v in (-0.08, 0.0, 0.08):
            for w in (-0.8, 0.0, 0.8):
                if v == 0.0 and w == 0.0:
                    continue
                m0, mt = self.margins(px, py, thr, v, w)
                # final-pose margin matters most
                x, y, th = predict(v, w, self.horizon, self.dt)[-1]
                c, s = math.cos(th), math.sin(th)
                qx = c * (px - x) + s * (py - y)
                qy = -s * (px - x) + c * (py - y)
                mf = float(np.min(footprint_distance(qx, qy) - thr)) if px.size else 10.0
                if mt < min(m0, 0.0):
                    continue
                score = mf + 0.2 * mt - (0.01 if v < 0 else 0.0)
                if score > best_m:
                    best, best_m = (v, w), score
        return best


def lane_margin(lane, pose, px, py, fm, offsets=np.arange(-0.04, 0.0401, 0.01),
                stop_fixed=R.CLEAR_FIXED + 0.025, stop_foreign=R.CLEAR_FOREIGN + 0.025):
    """Worst-case best margin of the chassis driven along `lane` (map frame), against the
    current scan (base frame at `pose`).
    """
    x0, y0, th0 = pose
    c0, s0 = math.cos(th0), math.sin(th0)
    # scan to map frame
    mx = x0 + c0 * px - s0 * py
    my = y0 + s0 * px + c0 * py
    thr = np.where(fm, stop_foreign, stop_fixed)
    pts = [lane[0]]
    for (ax, ay) in lane[1:]:
        bx, by = pts[-1]
        n = int(math.hypot(ax - bx, ay - by) / 0.02)
        for i in range(1, n + 1):
            pts.append((bx + (ax - bx) * i / n, by + (ay - by) * i / n))
        if n == 0:
            pts.append((ax, ay))
    worst = 10.0
    for i, (x, y) in enumerate(pts):
        a = pts[max(0, i - 3)]
        b = pts[min(len(pts) - 1, i + 3)]
        th = math.atan2(b[1] - a[1], b[0] - a[0])
        c, s = math.cos(th), math.sin(th)
        near = np.hypot(mx - x, my - y) < 0.8
        if not near.any():
            continue
        qx0, qy0, t = mx[near] - x, my[near] - y, thr[near]
        best = -10.0
        for o in offsets:
            # shift sideways by o (left normal = (-s, c))
            dx, dy = qx0 + s * o, qy0 - c * o
            qx = c * dx + s * dy
            qy = -s * dx + c * dy
            best = max(best, float(np.min(footprint_distance(qx, qy) - t)))
        worst = min(worst, best)
    return worst


def straight_crossing(lane, pose, px, py, fm, max_dev=0.08,
                      headings=np.radians(np.arange(-12, 12.1, 2)),
                      offsets=np.arange(-0.05, 0.0501, 0.005), ext=0.10,
                      stop_fixed=R.CLEAR_FIXED + 0.025, stop_foreign=R.CLEAR_FOREIGN + 0.025):
    """For a short, nearly straight lane (a gap between two things): the best STRAIGHT line
    through it.
    """
    lane = np.asarray(lane, float)
    if len(lane) < 2:
        return None
    cen = lane.mean(axis=0)
    q = lane - cen
    w, v = np.linalg.eigh(q.T @ q)
    d = v[:, 1]
    if np.dot(lane[-1] - lane[0], d) < 0:
        d = -d
    u = q @ d
    if u.max() - u.min() < 0.05:
        return None
    dev = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0])
    if dev.max() > max_dev:
        return None
    L = float(u.max() - u.min())
    mid = cen + d * 0.5 * (u.max() + u.min())
    x0, y0, th0 = pose
    c0, s0 = math.cos(th0), math.sin(th0)
    mx = x0 + c0 * px - s0 * py
    my = y0 + s0 * px + c0 * py
    near = np.hypot(mx - mid[0], my - mid[1]) < 0.5 * L + 0.6
    if not near.any():
        return None
    qx, qy = mx[near] - mid[0], my[near] - mid[1]
    thr = np.where(fm[near], stop_foreign, stop_fixed)
    th_lane = math.atan2(d[1], d[0])
    us = np.arange(-0.5 * L - ext, 0.5 * L + ext + 1e-9, 0.02)
    best = (-10.0, None, None)
    for dh in headings:
        h = th_lane + dh
        c, s = math.cos(h), math.sin(h)
        u = c * qx + s * qy                   # along the line
        v = -s * qx + c * qy                  # across (left +)
        for o in offsets:
            # chassis at (us[k], o) heading h: points in the chassis frame
            m = footprint_distance((u[None, :] - us[:, None]).ravel(),
                                   np.broadcast_to(v[None, :] - o, (len(us), len(v))).ravel())
            worst = float(np.min(m.reshape(len(us), len(v)) - thr[None, :]))
            if worst > best[0]:
                p0 = mid + np.array([-s * o, c * o]) + us[0] * np.array([c, s])
                p1 = mid + np.array([-s * o, c * o]) + us[-1] * np.array([c, s])
                best = (worst, tuple(p0), tuple(p1))
    return best


def segment_margin(p0, p1, pose, px, py, fm, step=0.02,
                   stop_fixed=R.CLEAR_FIXED + 0.025, stop_foreign=R.CLEAR_FOREIGN + 0.025):
    """Worst spare room (to the safety filter's limits) of the chassis driven along the straight
    segment p0 -> p1, lined up with it, every `step`.
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.hypot(*(p1 - p0)))
    if L < 1e-6:
        return -10.0
    h = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    c, s = math.cos(h), math.sin(h)
    x0, y0, th0 = pose
    c0, s0 = math.cos(th0), math.sin(th0)
    mx = x0 + c0 * px - s0 * py - p0[0]
    my = y0 + s0 * px + c0 * py - p0[1]
    u = c * mx + s * my
    v = -s * mx + c * my
    near = (u > -0.6) & (u < L + 0.6) & (np.abs(v) < 0.6)
    if not near.any():
        return 1.0
    u, v = u[near], v[near]
    thr = np.where(fm[near], stop_foreign, stop_fixed)
    us = np.arange(0.0, L + 1e-9, step)
    m = footprint_distance((u[None, :] - us[:, None]).ravel(),
                           np.broadcast_to(v[None, :], (len(us), len(v))).ravel())
    return float(np.min(m.reshape(len(us), len(v)) - thr[None, :]))
