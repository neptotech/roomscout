#!/usr/bin/env python3
"""Offline 2D test bench (no ROS / Gazebo needed)."""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from roomscout_autonomy import world_gen  # noqa: E402
from roomscout_autonomy.core import robot as R  # noqa: E402
from roomscout_autonomy.core import geom2d, evaluation  # noqa: E402
from roomscout_autonomy.core.coverage import coverage  # noqa: E402
from roomscout_autonomy.core.explorer_core import ExplorerCore  # noqa: E402
from roomscout_autonomy.core.safety_filter import SafetyFilter  # noqa: E402


class Lidar:
    def __init__(self, manifest, n=360, rmin=0.12, rmax=8.0, noise=0.01, rng=None):
        self.n, self.rmin, self.rmax, self.noise = n, rmin, rmax, noise
        self.rng = rng or np.random.default_rng(0)
        self.boxes, self.circles = [], []
        z = R.LIDAR_Z
        for e in manifest['entities']:
            for p in e['prims']:
                if p['type'] == 'sphere':
                    zc = p['z0'] + p['r']
                    if abs(zc - z) < p['r']:
                        rz = math.sqrt(p['r'] ** 2 - (zc - z) ** 2)
                        self.circles.append((p['x'], p['y'], rz))
                    continue
                if not (p['z0'] <= z <= p['z1']):
                    continue
                if p['type'] == 'box':
                    self.boxes.append(p)
                else:
                    self.circles.append((p['x'], p['y'], p['r']))
        self.inc = 2 * math.pi / n

    def scan(self, x, y, yaw):
        ang = yaw + np.arange(self.n) * self.inc
        dx, dy = np.cos(ang), np.sin(ang)
        best = np.full(self.n, np.inf)
        for p in self.boxes:
            c, s = math.cos(p['yaw']), math.sin(p['yaw'])
            ox, oy = x - p['x'], y - p['y']
            lox, loy = c * ox + s * oy, -s * ox + c * oy
            ldx, ldy = c * dx + s * dy, -s * dx + c * dy
            hx, hy = p['sx'] / 2, p['sy'] / 2
            with np.errstate(divide='ignore', invalid='ignore'):
                t1x, t2x = (-hx - lox) / ldx, (hx - lox) / ldx
                t1y, t2y = (-hy - loy) / ldy, (hy - loy) / ldy
            tmin = np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
            tmax = np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
            hit = (tmax >= tmin) & (tmax > 0)
            t = np.where(tmin > 0, tmin, tmax)
            best = np.where(hit & (t < best), t, best)
        for (cx, cy, r) in self.circles:
            ox, oy = x - cx, y - cy
            b = ox * dx + oy * dy
            cc = ox * ox + oy * oy - r * r
            disc = b * b - cc
            ok = disc >= 0
            t = -b - np.sqrt(np.where(ok, disc, 0))
            best = np.where(ok & (t > 0) & (t < best), t, best)
        r = best + self.rng.normal(0, self.noise, self.n)
        r[(best > self.rmax) | (r < self.rmin)] = np.inf
        return r


class Mapper:
    """Hit/pass counting occupancy grid fed with true pose (stand-in for slam_toolbox, which
    also uses hit ratios).
    """

    def __init__(self, x0, y0, x1, y1, res=0.05, min_pass=2, jitter=(0.01, 0.004), rng=None):
        self.min_pass, self.jitter = min_pass, jitter
        self.rng = rng or np.random.default_rng(1)
        self.res, self.ox, self.oy = res, x0, y0
        self.w = int(math.ceil((x1 - x0) / res))
        self.h = int(math.ceil((y1 - y0) / res))
        self.hits = np.zeros((self.h, self.w))
        self.passes = np.zeros((self.h, self.w))

    def update(self, lx, ly, lyaw, ranges, inc, rmax):
        if self.jitter:
            lx += self.rng.normal(0, self.jitter[0])
            ly += self.rng.normal(0, self.jitter[0])
            lyaw += self.rng.normal(0, self.jitter[1])
        ang = lyaw + np.arange(ranges.size) * inc
        hit = np.isfinite(ranges)
        rr = np.where(hit, ranges, rmax)
        steps = np.arange(0, rmax, self.res * 0.5)
        for i in range(0, ranges.size):
            d = steps[steps < rr[i] - self.res * 0.7]
            fx = lx + d * math.cos(ang[i])
            fy = ly + d * math.sin(ang[i])
            c = np.floor((fx - self.ox) / self.res).astype(int)
            r = np.floor((fy - self.oy) / self.res).astype(int)
            k = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
            cells = np.unique(r[k] * self.w + c[k])
            self.passes.flat[cells] += 1
            if hit[i]:
                hx, hy = lx + rr[i] * math.cos(ang[i]), ly + rr[i] * math.sin(ang[i])
                c1 = int(math.floor((hx - self.ox) / self.res))
                r1 = int(math.floor((hy - self.oy) / self.res))
                if 0 <= c1 < self.w and 0 <= r1 < self.h:
                    self.hits[r1, c1] += 1

    def grid(self):
        g = np.full(self.hits.shape, -1, dtype=np.int16)
        tot = self.hits + self.passes
        g[self.passes >= self.min_pass] = 0
        occ = (self.hits >= 1) & (self.hits / np.maximum(tot, 1) >= 0.25)
        g[occ] = 100
        return g


def true_coverage(manifest, grid, mapper):
    return evaluation.true_coverage(manifest, grid, mapper.ox, mapper.oy, mapper.res)


def run(world, seed, time_limit=600.0, png=None, verbose=False):
    man = world_gen.generate(world, seed)
    rng = np.random.default_rng(seed)
    lidar = Lidar(man, rng=rng)
    xmin = min(p['x'] - 1 for e in man['entities'] for p in e['prims'])
    xmax = max(p['x'] + 1 for e in man['entities'] for p in e['prims'])
    ymin = min(p['y'] - 1 for e in man['entities'] for p in e['prims'])
    ymax = max(p['y'] + 1 for e in man['entities'] for p in e['prims'])
    mapper = Mapper(xmin, ymin, xmax, ymax, rng=np.random.default_rng(seed + 1000))
    last_map_pose = None
    driven = 0.0
    ex = ExplorerCore()
    safety = SafetyFilter()
    x, y, yaw = man['spawn']['x'], man['spawn']['y'], man['spawn']['yaw']
    dt = 0.1
    t = 0.0
    traj = [(x, y)]
    min_clear = {e['name']: 9.0 for e in man['entities'] if e['cls'] in ('fixed', 'foreign')}
    cls = {e['name']: e['cls'] for e in man['entities']}
    prims = {e['name']: e['prims'] for e in man['entities']}
    collided = None
    last_plan = -9
    safety_stops = 0
    plan_time = 0.0
    while t < time_limit:
        lx = x + math.cos(yaw) * R.LIDAR_X
        ly = y + math.sin(yaw) * R.LIDAR_X
        ranges = lidar.scan(lx, ly, yaw)
        # like slam_toolbox: a scan is only added after 0.10 m or 0.15 rad of motion
        moved = None if last_map_pose is None else \
            math.hypot(x - last_map_pose[0], y - last_map_pose[1])
        if moved is None or moved >= 0.10 \
                or abs(math.atan2(math.sin(yaw - last_map_pose[2]),
                                  math.cos(yaw - last_map_pose[2]))) >= 0.15:
            mapper.update(lx, ly, yaw, ranges, lidar.inc, lidar.rmax)
            last_map_pose = (x, y, yaw)
        ex.process_scan(ranges, 0.0, lidar.inc, lidar.rmin, lidar.rmax, (lx, ly, yaw))
        if t - last_plan >= 1.0:
            g = mapper.grid()
            ex.set_map(g.ravel(), mapper.res, mapper.ox, mapper.oy, mapper.w, mapper.h)
            t0 = time.time()
            ex.replan((x, y, yaw), t)
            plan_time = max(plan_time, time.time() - t0)
            last_plan = t
        v, w = ex.step((x, y, yaw), t)
        px, py, fm = ex.scan_cache
        v2, w2, st, _ = safety.filter(px, py, fm, v, w)
        if st == 'STOP':
            safety_stops += 1
        # integrate
        driven += abs(v2) * dt
        x += v2 * math.cos(yaw) * dt
        y += v2 * math.sin(yaw) * dt
        yaw += w2 * dt
        t += dt
        traj.append((x, y))
        poly = R.footprint_polygon(x, y, yaw)
        for name, ps in prims.items():
            if cls[name] == 'floor':
                continue
            for p in ps:
                d = geom2d.robot_prim_distance(poly, p)
                if d is not None and d < min_clear[name]:
                    min_clear[name] = d
                    if d <= 0.0 and collided is None:
                        collided = (name, t)
        if collided:
            break
        if ex.state == ExplorerCore.COMPLETE:
            break
        if verbose and int(t * 10) % 300 == 0:
            print('t=%.0f state=%s goal=%s' % (t, ex.state, ex.goal))
    g = mapper.grid()
    cov_est = coverage(g.ravel(), mapper.w, mapper.h, mapper.res)[0]
    cov_true = true_coverage(man, g, mapper)
    cov_int, miss_int = evaluation.interior_coverage(man, g, mapper.ox, mapper.oy, mapper.res)
    # furniture-leg recognition vs ground truth: toys wrongly called legs
    legs = np.array(ex.leg_posts).reshape(-1, 2)
    leg_fp = 0
    for e in man['entities']:
        if e['cls'] != 'foreign' or not len(legs):
            continue
        for p in e['prims']:
            r = p.get('r', 0.5 * math.hypot(p.get('sx', 0), p.get('sy', 0)))
            if np.min(np.hypot(legs[:, 0] - p['x'], legs[:, 1] - p['y'])) <= r + 0.05:
                leg_fp += 1
                break
    worst_f = min([v for k, v in min_clear.items() if cls[k] == 'foreign'] or [9])
    worst_x = min([v for k, v in min_clear.items() if cls[k] == 'fixed'] or [9])
    result = dict(world=man["world"], seed=seed, t=round(t, 1), state=ex.state,
                  lanes=list(ex.lane_log), gate_log=list(ex.gate_log), reentries=ex.gate_reentries,
                  collided=collided, min_foreign=round(worst_f, 3), min_fixed=round(worst_x, 3),
                  cov_est=round(cov_est, 3), cov_true=round(cov_true, 3),
                  n_obj=sum(1 for e in man['entities'] if e['cls'] == 'foreign'),
                  tracked=len(ex.foreign.blobs()), goals=ex.goals_reached,
                  failed=ex.goals_failed, plan_s=round(plan_time, 2),
                  driven=round(driven, 1), goal_changes=ex.goal_changes,
                  cov_int=round(cov_int, 3), miss_int=round(miss_int, 2),
                  legs=len(legs), leg_fp=leg_fp, leg_posts=legs.round(3).tolist())
    if png:
        draw(png, man, mapper, g, traj, ex, result)
    return result


def draw(png, man, mapper, g, traj, ex, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Circle
    fig, ax = plt.subplots(figsize=(7, 7))
    img = np.full(g.shape + (3,), 0.6)
    img[g == 0] = 1.0
    img[g == 100] = 0.0
    ax.imshow(img, origin='lower', extent=(mapper.ox, mapper.ox + mapper.w * mapper.res,
                                           mapper.oy, mapper.oy + mapper.h * mapper.res))
    for e in man['entities']:
        col = {'fixed': 'tab:blue', 'foreign': 'tab:red', 'floor': 'tab:green'}[e['cls']]
        for p in e['prims']:
            if p['type'] == 'box':
                ax.add_patch(Polygon(geom2d.box_poly(p), fill=False, ec=col, lw=0.8))
            else:
                ax.add_patch(Circle((p['x'], p['y']), p['r'], fill=False, ec=col, lw=0.8))
    fc = ex.foreign.cells()
    if len(fc):
        ax.plot(fc[:, 0], fc[:, 1], 's', ms=2, color='orange')
    for (ox, oy, r) in ex.foreign.blobs():
        ax.add_patch(Circle((ox, oy), r + R.CLEAR_FOREIGN, fill=False, ec='orange', lw=0.4))
    tr = np.array(traj)
    ax.plot(tr[:, 0], tr[:, 1], 'm-', lw=1)
    ax.plot(tr[0, 0], tr[0, 1], 'go')
    ax.set_title('%(world)s seed %(seed)s  t=%(t)ss  cov=%(cov_true)s  '
                 'minF=%(min_foreign)s minX=%(min_fixed)s' % result, fontsize=9)
    ax.set_aspect('equal')
    fig.savefig(png, dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--world', default='bedroom')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--png')
    ap.add_argument('-v', action='store_true')
    a = ap.parse_args()
    print(run(a.world, a.seed, png=a.png, verbose=a.v))
