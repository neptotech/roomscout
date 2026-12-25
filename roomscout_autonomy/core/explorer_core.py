"""Frontier-exploration state machine, independent of ROS.

ExplorerCore.step() is called at the control rate with the robot pose in the
map frame and returns a raw (v, w) command. ExplorerCore.replan() is called
at a slower rate with the latest SLAM grid.
"""
import math

import numpy as np

from . import robot as R
from .perception import (ForeignGrid, ScanClassifier, SeenMemory, StructureLookup,
                         LABEL_FOREIGN, LABEL_FIXED, furniture_legs, grid_free_fn, grid_open_fn,
                         near_any)
from .planner import GridPlanner, GridInfo


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class PurePursuit:
    def __init__(self, lookahead=0.30, v_max=0.20, w_max=1.0, turn_in_place=0.75):
        self.lookahead = lookahead
        self.v_max = v_max
        self.w_max = w_max
        self.turn_in_place = turn_in_place
        self.idx = 0

    def reset(self):
        self.idx = 0

    def command(self, path, x, y, yaw):
        if not path:
            return 0.0, 0.0, True
        # advance along the path to the nearest point (never go back)
        best_i, best_d = self.idx, 1e9
        for i in range(self.idx, min(len(path), self.idx + 40)):
            d = math.hypot(path[i][0] - x, path[i][1] - y)
            if d < best_d:
                best_i, best_d = i, d
        self.idx = best_i
        gx, gy = path[-1]
        dgoal = math.hypot(gx - x, gy - y)
        if dgoal < 0.10:
            return 0.0, 0.0, True
        tx, ty = gx, gy
        for i in range(self.idx, len(path)):
            if math.hypot(path[i][0] - x, path[i][1] - y) >= self.lookahead:
                tx, ty = path[i]
                break
        alpha = wrap(math.atan2(ty - y, tx - x) - yaw)
        if abs(alpha) > self.turn_in_place:
            w = max(-self.w_max, min(self.w_max, 1.8 * alpha))
            return 0.0, w, False
        ld = max(math.hypot(tx - x, ty - y), 0.05)
        v = self.v_max * (1.0 - 0.6 * abs(alpha) / self.turn_in_place)
        v = min(v, 0.6 * dgoal + 0.04)
        w = v * 2.0 * math.sin(alpha) / ld
        w = max(-self.w_max, min(self.w_max, w))
        return v, w, False


class ExplorerCore:
    INIT_SPIN = 'INIT_SPIN'
    EXPLORING = 'EXPLORING'
    ARRIVED = 'ARRIVED'
    RECOVERY = 'RECOVERY'
    COMPLETE = 'COMPLETE'
    STOPPED = 'STOPPED'

    def __init__(self, params=None):
        p = dict(stuck_timeout=12.0, arrive_wait=1.5, complete_confirm=4.0,
                 blacklist_radius=0.45, arrive_blacklist_radius=0.2, recovery_time=2.0,
                 init_spin_speed=0.6, max_goal_time=60.0, init_spin_timeout=0.5,
                 still_window=25.0, still_dist=0.15, arrive_max_wait=10.0,
                 replan_max_age=3.0, look_speed=0.5, cleanup_spots=6,
                 narrow_lookahead=0.6, narrow_speed=0.07, narrow_timeout=150.0,
                 narrow_stall=20.0, gate_stuck=5.0, retreat_dist=0.6, retreat_time=25.0,
                 retreat_speed=0.06, retreat_clear=0.10, probe_dist=0.35,
                 probe_scans=5, probe_timeout=8.0, probe_min_margin=0.01,
                 probe_min_margin_big=0.0, probe_big_gain=150,
                 observe_delay=4.0, unwedge_time=8.0, leg_radius=0.06)
        if params:
            p.update(params)
        self.p = p
        self.classifier = ScanClassifier()
        self.foreign = ForeignGrid()
        self.structure = StructureLookup()
        self.seen = SeenMemory()
        self.planner = GridPlanner()
        self.pursuit = PurePursuit()
        self.state = self.INIT_SPIN
        self.spin_acc = 0.0
        self.spin_t0 = 0.0
        self.anchor = None      # (x, y, t): watchdog for dithering in place
        self.narrow = []        # per path point: lined-up-only cell
        self.corridor = None    # active narrow-passage manoeuvre
        self.closed_passages = []   # narrow passages we failed to get through
        self.last_yaw = None
        self.grid = None
        self.info = None
        self.plan = None
        self.path = []
        self.goal = None
        self.target = None
        self.goal_t0 = 0.0
        self.best_goal_dist = 1e9
        self.last_progress_t = 0.0
        self.act_pose = None
        self.goal_time_limit = self.p['max_goal_time']
        self.goal_fails = {}
        self.blacklist = []
        self.arrive_t = 0.0
        self.no_frontier_since = None
        self.recover_until = 0.0
        self.recover_cmd = (0.0, 0.0)
        self.scan_cache = None    # (px, py, foreign_mask) in base frame
        self.status_text = ''
        self.goals_reached = 0
        self.goals_failed = 0
        # map bookkeeping: SLAM can go quiet for a while (busy CPU, turning in place).
        self.map_version = 0
        # end game: before declaring "done", re-check near-passable gaps up close
        # and look at the room from a few more spots
        self.goal_mode = 'normal'
        self.visited = []
        self.gap_tries = []
        self.cleanup_left = self.p['cleanup_spots']
        self.plan_version = -1          # map version the last applied plan used
        self.pending_version = -1
        self.arrive_version = 0
        self.last_plan_t = -1e9
        self.last_plan_key = None
        self.goal_changes = 0
        self.corridors_used = 0
        self.goal_gain = 0.0
        self.target_size = 0
        # breadcrumbs of where the chassis has actually been: when the robot gets wedged (e.g. in a
        # lane that turned out too tight), backing out along them is the one move known to fit
        self.trail = []
        self.retreat = None
        self.retreats = 0
        self.retreat_starts = []
        self.obs_points = []
        self.leg_posts = []          # (x, y) of recognised furniture legs
        self.lane_log = []           # (measured spare m, view behind, entered?) per lane probe
        self.legs_version = 0
        self.unwedge_t0 = None
        self.unwedge_goal = 0.02
        self.block_t0 = None
        self.unwedge_count = 0
        self.scan_pose = None
        self.scan_seq = 0
        self.lanes_rejected = 0
        self.gate_reentries = 0
        self.gate_log = []

    # -------------------------------------------------------------- inputs
    def set_map(self, data, res, ox, oy, width, height):
        grid = np.asarray(data, dtype=np.int16)
        info = GridInfo(res, ox, oy, width, height)
        same = (self.grid is not None and self.grid.shape == grid.shape
                and (self.info.ox, self.info.oy) == (info.ox, info.oy)
                and np.array_equal(self.grid, grid))
        if not same:
            self.map_version += 1
        self.grid = grid
        self.info = info
        self.structure.update(self.grid, res, ox, oy, width, height)
        self.seen.update(self.grid, res, ox, oy, width, height)
        self.update_legs()

    def update_legs(self):
        """Furniture legs among the remembered object hits (see furniture_legs)."""
        if self.grid is None:
            return
        i = self.info
        cells = self.foreign.cells()
        new = furniture_legs(cells, is_free=grid_free_fn(self.grid, i.res, i.ox, i.oy, i.w, i.h),
                             is_open=grid_open_fn(self.grid, i.res, i.ox, i.oy, i.w, i.h))
        keep = [p for p in self.leg_posts if self._still_post(p, cells)]
        for p in new:
            if not keep or not near_any([p[0]], [p[1]], np.array(keep), 0.04)[0]:
                keep.append((float(p[0]), float(p[1])))
        if len(keep) != len(self.leg_posts):
            self.legs_version += 1
        self.leg_posts = keep

    @staticmethod
    def _still_post(p, cells, ring=0.12, thin=0.04):
        """A leg stays a leg only while its hits are still a thin isolated post (a toy seen
        from more sides grows and drops out)."""
        if not len(cells):
            return False
        d = np.hypot(cells[:, 0] - p[0], cells[:, 1] - p[1])
        near = d <= ring
        return bool(near.any() and (d[near] <= thin).all())

    def process_scan(self, ranges, angle_min, angle_inc, rmin, rmax, lidar_pose):
        """lidar_pose: (x, y, yaw) of the LiDAR in the map frame. Also caches scan points in the
        base frame for recovery decisions.
        """
        labels, xs, ys, segs = self.classifier.classify(ranges, angle_min, angle_inc,
                                                        rmin, rmax)
        lx, ly, lyaw = lidar_pose
        c, s = math.cos(lyaw), math.sin(lyaw)
        wx = lx + c * xs - s * ys
        wy = ly + s * xs + c * ys
        fo = labels == LABEL_FOREIGN
        fx = labels == LABEL_FIXED
        self.foreign.update(np.stack([wx[fo], wy[fo]], axis=1) if fo.any() else None,
                            np.stack([wx[fx], wy[fx]], axis=1) if fx.any() else None)
        valid = labels > 0
        # scan points on big mapped structures (e.g. door jambs) and on
        # recognised furniture legs are fixed
        foreign_now = fo & ~self.structure.contains(wx, wy)
        if self.leg_posts and foreign_now.any():
            foreign_now &= ~near_any(wx, wy, np.array(self.leg_posts), self.p['leg_radius'])
        xs_s = getattr(self.classifier, 'xs_s', xs)
        ys_s = getattr(self.classifier, 'ys_s', ys)
        self.scan_cache = (xs_s[valid] + R.LIDAR_X, ys_s[valid] + R.LIDAR_Y, foreign_now[valid])
        self.scan_pose = (lx - c * R.LIDAR_X + s * R.LIDAR_Y,
                          ly - s * R.LIDAR_X - c * R.LIDAR_Y, lyaw)
        self.scan_seq += 1
        return labels

    # -------------------------------------------------------------- planning
    def plan_inputs(self, pose, now=None):
        """Snapshot of everything the (slow) planner needs, or None."""
        if self.grid is None or self.state in (self.COMPLETE, self.STOPPED, self.INIT_SPIN):
            return None
        exploring = self.state == self.EXPLORING
        key = (self.map_version, len(self.blacklist), len(self.closed_passages), self.state,
               self.legs_version)
        if self.goal_mode != 'normal' and exploring and self.goal is not None and self.path:
            return None       # en route to an end-game spot: just get there
        if now is not None and key == self.last_plan_key and \
                now - self.last_plan_t < self.p['replan_max_age'] and \
                (self.state == self.ARRIVED or (exploring and self.goal is not None
                                                and self.path)):
            return None
        if now is not None:
            self.last_plan_key = key
            self.last_plan_t = now
        self.pending_version = self.map_version
        fc = self.foreign.cells()
        legs = np.array(self.leg_posts).reshape(-1, 2)
        if len(legs) and len(fc):
            fc = fc[~near_any(fc[:, 0], fc[:, 1], legs, self.p['leg_radius'])]
        return dict(grid=self.grid, info=self.info, robot_xy=(pose[0], pose[1]),
                    foreign_cells=fc, extra_fixed=legs, blacklist=list(self.blacklist),
                    keep_goal=self.goal if exploring else None,
                    keep_target=self.target if exploring else None,
                    closed_passages=list(self.closed_passages),
                    seen=self.seen.mask_for(self.info.res, self.info.ox, self.info.oy,
                                            self.info.w, self.info.h),
                    endgame=dict(visited=list(self.visited), gap_tries=list(self.gap_tries),
                                 cleanup_left=self.cleanup_left),
                    # skip the last few seconds: SLAM has not drawn them in yet
                    observed=[(px, py) for (px, py, pt) in self.obs_points
                              if now is None or now - pt > self.p['observe_delay']])

    def replan(self, pose, now):
        inputs = self.plan_inputs(pose, now)
        if inputs is None:
            return
        res, _ = self.planner.plan(**inputs)
        self.apply_plan(res, now)

    def apply_plan(self, res, now):
        if self.state in (self.COMPLETE, self.STOPPED, self.INIT_SPIN):
            return
        self.plan = res
        self.plan_version = self.pending_version
        if res.goal is None:
            if self.no_frontier_since is None:
                self.no_frontier_since = now
            self.path = []
            self.status_text = '%s [%s]' % (res.reason, getattr(res, 'diag', ''))
            if now - self.no_frontier_since >= self.p['complete_confirm'] and \
                    self.state != self.RECOVERY:
                self.state = self.COMPLETE
            return
        self.no_frontier_since = None
        if self.state in (self.ARRIVED, self.RECOVERY):
            return
        new_goal = self.goal is None or math.hypot(res.goal[0] - self.goal[0],
                                                   res.goal[1] - self.goal[1]) > 0.3
        self.path = res.path
        self.narrow = list(res.narrow) if res.narrow else [False] * len(res.path)
        self.target = res.target
        if res.target_size >= 0:
            self.target_size = res.target_size
        self.pursuit.reset()
        mode = getattr(res, 'mode', 'normal')
        if new_goal and mode == 'gap check' and res.gap is not None:
            self.gap_tries.append(res.gap)
        if new_goal and mode == 'cleanup':
            self.cleanup_left -= 1
        if new_goal:
            self.goal_mode = mode
        if new_goal:
            self.goal_changes += 1
            self.unwedge_count = 0
            self.goal = res.goal
            self.goal_t0 = now
            self.goal_gain = float(res.target_size) if res.target_size > 0 else 0.0
            self.best_goal_dist = 1e9
            self.last_progress_t = now
            self.act_pose = None
            plen = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                       for a, b in zip(res.path[:-1], res.path[1:])) if res.path else 0.0
            # long trips (and slow stretches past objects) need more than 60 s
            self.goal_time_limit = max(self.p['max_goal_time'], 20.0 + plen / 0.06)
        else:
            self.goal = res.goal
        self.state = self.EXPLORING

    # -------------------------------------------------------------- control
    def step(self, pose, now):
        x, y, yaw = pose
        if self.state in (self.COMPLETE, self.STOPPED):
            return 0.0, 0.0
        if self.retreat is not None:
            cmd = self._retreat_step(x, y, yaw, now)
            if cmd is not None:
                return cmd
        if not self.obs_points or math.hypot(x - self.obs_points[-1][0],
                                             y - self.obs_points[-1][1]) > 0.25:
            self.obs_points.append((x, y, now))
        if self.retreat is not None:
            pass
        elif not self.trail or math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) > 0.03:
            # keep the trail a simple path: coming back near a recent breadcrumb
            # cuts the loop (dithering in place must not leave points ahead)
            for i in range(len(self.trail) - 2, max(-1, len(self.trail) - 60), -1):
                if math.hypot(x - self.trail[i][0], y - self.trail[i][1]) < 0.04:
                    del self.trail[i + 1:]
                    break
            self.trail.append((x, y))
            del self.trail[:-200]
        if self.state == self.INIT_SPIN:
            if self.last_yaw is not None:
                self.spin_acc += abs(wrap(yaw - self.last_yaw))
            else:
                self.spin_t0 = now
            self.last_yaw = yaw
            # stop spinning after one turn, or if the spin is blocked/too slow
            if self.spin_acc >= 2 * math.pi or now - self.spin_t0 > self.p['init_spin_timeout']:
                self.state = self.EXPLORING
                self.last_progress_t = now
                return 0.0, 0.0
            return 0.0, self.p['init_spin_speed']
        if self.state == self.RECOVERY:
            if now < self.recover_until:
                return self.recover_cmd
            self.state = self.EXPLORING
            self.goal = None
            self.path = []
            return 0.0, 0.0
        if self.state == self.ARRIVED:
            # the LiDAR mapped this spot on the way in; no waiting, no turning on the spot (a 360
            # deg scanner sees nothing new by turning).
            if self.goal is not None:
                self.blacklist.append((self.goal[0], self.goal[1],
                                       self.p['arrive_blacklist_radius']))
                self.visited.append((self.goal[0], self.goal[1]))
            self.goal_mode = 'normal'
            self.anchor = None
            self.goal = None
            self.target = None
            self.path = []
            self.state = self.EXPLORING
            return 0.0, 0.0
        if self.corridor is None and self.scan_cache is not None:
            slack = self._min_slack()
            if self.unwedge_t0 is None and slack < -0.005:
                self.unwedge_t0 = now
                self.unwedge_goal = 0.02
                self.unwedge_count += 1
            if self.unwedge_t0 is not None:
                if slack >= self.unwedge_goal or now - self.unwedge_t0 > self.p['unwedge_time']:
                    self.unwedge_t0 = None
                    self.pursuit.reset()
                else:
                    from .safety_filter import SafetyFilter
                    if self.unwedge_count <= 3:         # not stuck: getting clear
                        self.last_progress_t = now      # (a 4th time for the same
                        self.anchor = (x, y, now)       # goal: let the watchdog act)
                    return SafetyFilter().best_escape(*self.scan_cache)
        # watchdog: goals keep changing but the robot does not get anywhere
        if self.anchor is None or math.hypot(x - self.anchor[0], y - self.anchor[1]) \
                > self.p['still_dist']:
            self.anchor = (x, y, now)
        elif now - self.anchor[2] > self.p['still_window'] and self.goal is not None:
            self.anchor = (x, y, now)
            self.start_recovery(now)
            return self.recover_cmd
        if self.goal is not None:
            dgoal = math.hypot(self.goal[0] - x, self.goal[1] - y)
            if dgoal < self.best_goal_dist - 0.05:
                self.best_goal_dist = dgoal
                self.last_progress_t = now
            # turning round for a goal behind, or creeping slowly past an object,
            # is progress too (the straight-line distance does not shrink then)
            if self.act_pose is None:
                self.act_pose = (x, y, yaw)
            elif math.hypot(x - self.act_pose[0], y - self.act_pose[1]) > 0.08 or \
                    abs(wrap(yaw - self.act_pose[2])) > 0.5:
                self.act_pose = (x, y, yaw)
                self.last_progress_t = now
            if now - self.last_progress_t > self.p['stuck_timeout'] or \
                    now - self.goal_t0 > self.goal_time_limit:
                self.start_recovery(now)
                return self.recover_cmd
        if not self.path:
            return 0.0, 0.0
        if self.corridor is None and \
                self.planner.path_blocked(self.path, self.pursuit.idx, (x, y)):
            self.path = []
            return 0.0, 0.0
        cmd = self.narrow_control(x, y, yaw, now)
        if cmd is not None:
            return cmd
        v, w, done = self.pursuit.command(self.path, x, y, yaw)
        if done:
            self.goals_reached += 1
            self.state = self.ARRIVED
            self.arrive_t = now
            self.arrive_version = self.map_version
            return 0.0, 0.0
        # the safety filter will refuse this (typically: turning on the spot would swing the rear
        # corner into a keep-out zone).
        if self.scan_cache is not None and (abs(v) > 1e-3 or abs(w) > 1e-3):
            from .safety_filter import SafetyFilter
            if SafetyFilter().filter(*self.scan_cache, v, w)[2] == 'STOP':
                if self.block_t0 is None:
                    self.block_t0 = now
                elif now - self.block_t0 > 1.0:
                    self.block_t0 = None
                    self.unwedge_t0 = now
                    self.unwedge_goal = 0.05
                    self.unwedge_count += 1
                    return SafetyFilter().best_escape(*self.scan_cache)
            else:
                self.block_t0 = None
        return v, w

    def start_recovery(self, now):
        self.goals_failed += 1
        self.goal_mode = 'normal'
        if self.corridor is not None:
            # the narrow passage was the problem, not the goal: close the passage
            (ax, ay), (bx, by) = self.corridor['entry'], self.corridor['exit']
            mx, my = (ax + bx) / 2, (ay + by) / 2
            self.closed_passages.append((mx, my, math.hypot(bx - ax, by - ay) / 2 + 0.1))
            self.corridor = None
            from .safety_filter import SafetyFilter
            self.recover_cmd = (SafetyFilter().best_escape(*self.scan_cache)
                                if self.scan_cache is not None else (0.0, 0.6))
            self.recover_until = now + self.p['recovery_time']
            self.state = self.RECOVERY
            self.path = []
            self.goal = None
            self.target = None
            self._maybe_retreat(now, force=True)
            return
        far = False
        if self.goal is not None and self.scan_pose is not None:
            far = math.hypot(self.goal[0] - self.scan_pose[0],
                             self.goal[1] - self.scan_pose[1]) > 1.0
        key = None if self.goal is None else (round(self.goal[0], 1), round(self.goal[1], 1))
        if key is not None:
            self.goal_fails[key] = self.goal_fails.get(key, 0) + 1
        if far and self.goal_fails.get(key, 0) < 2:
            # stuck far from the goal: the trouble is here, not there. Keep the
            # goal (it may be the last unseen area); retry once after the escape
            pass
        elif self.goal is not None:
            self.blacklist.append((self.goal[0], self.goal[1], self.p['blacklist_radius']))
        if not far and self.target is not None and (self.goal is None or math.hypot(
                self.target[0] - self.goal[0], self.target[1] - self.goal[1]) > 0.05):
            self.blacklist.append((self.target[0], self.target[1], self.p['blacklist_radius']))
        from .safety_filter import SafetyFilter
        if self.scan_cache is not None:
            self.recover_cmd = SafetyFilter().best_escape(*self.scan_cache)
        else:
            self.recover_cmd = (0.0, 0.6)
        self.recover_until = now + self.p['recovery_time']
        self.state = self.RECOVERY
        self.corridor = None
        self.path = []
        self.goal = None
        self.target = None
        self._maybe_retreat(now)

    def _min_slack(self):
        if self.scan_cache is None:
            return 10.0
        from .safety_filter import footprint_distance
        px, py, fm = self.scan_cache
        if not len(px):
            return 10.0
        thr = np.where(fm, R.CLEAR_FOREIGN, R.CLEAR_FIXED)
        return float(np.min(footprint_distance(px, py) - thr))

    def _maybe_retreat(self, now, force=False):
        """Wedged (little room on any side) or a narrow lane failed: back out along the
        breadcrumbs instead of a blind escape move.
        """
        if len(self.trail) < 3:
            return
        if not force and self._min_slack() > self.p['retreat_clear']:
            return
        x0, y0 = self.trail[-1]
        if sum(1 for (a, b) in self.retreat_starts if math.hypot(a - x0, b - y0) < 0.3) >= 2:
            return          # backing out did not help here before: plain escape
        self.retreat_starts.append((x0, y0))
        self.retreat = dict(t0=now, dist=0.0, last=self.trail[-1], start=self.trail[-1])
        self.retreats += 1
        self.state = self.RECOVERY
        self.recover_until = now + self.p['retreat_time']

    def _retreat_step(self, x, y, yaw, now):
        r = self.retreat
        r['dist'] += math.hypot(x - r['last'][0], y - r['last'][1])
        r['last'] = (x, y)
        while len(self.trail) > 1 and math.hypot(self.trail[-1][0] - x,
                                                 self.trail[-1][1] - y) < 0.06:
            self.trail.pop()
        stuck = now - r['t0'] > 6.0 and math.hypot(x - r['start'][0], y - r['start'][1]) < 0.04
        done = (stuck or len(self.trail) <= 1 or now - r['t0'] > self.p['retreat_time']
                or (r['dist'] > self.p['retreat_dist']
                    and self._min_slack() > self.p['retreat_clear'])
                or r['dist'] > 2.5 * self.p['retreat_dist'])
        if done:
            self.retreat = None
            self.state = self.EXPLORING
            self.goal = None
            self.path = []
            self.pursuit.reset()
            self.anchor = None
            return 0.0, 0.0
        # aim the BACK of the robot at a breadcrumb ~12 cm further back
        t = len(self.trail) - 1
        while t > 0 and math.hypot(self.trail[t][0] - x, self.trail[t][1] - y) < 0.12:
            t -= 1
        tx, ty = self.trail[t]
        bearing = math.atan2(ty - y, tx - x)
        alpha = wrap(bearing - (yaw + math.pi))       # back of the robot first
        if abs(alpha) > 2.2 and r['dist'] < 0.03:
            # the way back is in FRONT (the robot has turned round since): that
            # is not backing out - leave it to the normal escape / replanning
            self.retreat = None
            self.state = self.EXPLORING
            self.goal = None
            self.path = []
            self.pursuit.reset()
            self.anchor = None
            return 0.0, 0.0
        v = -self.p['retreat_speed'] * math.cos(alpha) if abs(alpha) < 0.6 else 0.0
        w = max(-0.5, min(0.5, 1.5 * alpha))
        return v, w

    # ------------------------------------------------------- narrow passages
    def _nearest_index(self, x, y):
        best_i, best_d = 0, 1e9
        for i, (px, py) in enumerate(self.path):
            d = math.hypot(px - x, py - y)
            if d < best_d:
                best_i, best_d = i, d
        return best_i

    def _plan_corridor(self, x, y):
        """Find a narrow stretch on the path just ahead: (entry_idx, exit_idx)."""
        if not self.path or not any(self.narrow):
            return None
        i = self._nearest_index(x, y)
        dist = 0.0
        k = None
        for j in range(i, len(self.path)):
            if j > i:
                dist += math.hypot(self.path[j][0] - self.path[j - 1][0],
                                   self.path[j][1] - self.path[j - 1][1])
            if dist > self.p['narrow_lookahead']:
                break
            if self.narrow[j]:
                k = j
                break
        if k is None:
            return None
        e = max(k - 1, i)
        j = k
        while j + 1 < len(self.path):
            nxt = self.narrow[j + 1] or (j + 2 < len(self.path) and self.narrow[j + 2])
            if not nxt:
                break
            j += 1
        j = min(j + 1, len(self.path) - 1)
        return e, j, k <= i

    def _centering(self):
        """Steer towards the side with more clearance margin (from the scan)."""
        if self.scan_cache is None:
            return 0.0
        px, py, fm = self.scan_cache
        win = (px > R.FOOT_XMIN - 0.05) & (px < R.FOOT_XMAX + 0.20)
        thr = np.where(fm, R.CLEAR_FOREIGN, R.CLEAR_FIXED)
        slack = np.where(py > 0, py - R.FOOT_YMAX, -py + R.FOOT_YMIN) - thr
        left = win & (py > 0) & (slack < 0.15)       # only things that are close
        right = win & (py < 0) & (slack < 0.15)
        if not left.any() or not right.any():
            return 0.0
        m_l = float(np.min(py[left] - R.FOOT_YMAX - thr[left]))
        m_r = float(np.min(-py[right] + R.FOOT_YMIN - thr[right]))
        return max(-0.25, min(0.25, 2.5 * (m_l - m_r)))

    def narrow_control(self, x, y, yaw, now):
        """Line up at the entrance of a narrow stretch, then drive straight through slowly while
        centring between the obstacles. None = not in a narrow part.
        """
        if self.corridor is None:
            seg = self._plan_corridor(x, y)
            if seg is None:
                return None
            e, j, inside = seg
            ex_, ey_ = self.path[j]
            if j - e < 2 or math.hypot(ex_ - x, ey_ - y) < 0.08:
                return None
            self.corridor = dict(entry=(x, y) if inside else self.path[e],
                                 exit=self.path[j], aligned=False, inside=inside,
                                 t0=now, approach=list(self.path[:e + 1]),
                                 lane=list(self.path[e:j + 1]), k=0,
                                 orig_lane=list(self.path[e:j + 1]), reentries=0,
                                 probe=None if inside else dict(m=[], seq=None, t0=None))
            self.corridors_used += 1
            if inside and self.scan_cache is not None and self.scan_pose is not None:
                from .safety_filter import straight_crossing
                px, py, fm = self.scan_cache
                sc = straight_crossing(self.corridor['lane'], self.scan_pose, px, py, fm)
                if sc is not None and sc[0] >= 0.0:
                    cmd = self._set_gate_line(self.corridor, sc[1], sc[2], x, y, yaw, now)
                    if cmd is not None:
                        return cmd
        c = self.corridor
        dex = math.hypot(c['exit'][0] - x, c['exit'][1] - y)
        if dex < c.get('d_best', 1e9) - 0.03:
            c['d_best'] = dex
            c['t_prog'] = now
        if now - c.get('t_prog', c['t0']) > self.p['narrow_stall'] or \
                now - c['t0'] > self.p['narrow_timeout']:
            self.start_recovery(now)      # closes this passage
            return self.recover_cmd
        (enx, eny), (exx, exy) = c['entry'], c['exit']
        lane = c['lane']
        # heading of the first few cm of the lane (the lane may curve)
        hx, hy = lane[min(len(lane) - 1, 3)]
        heading = math.atan2(hy - eny, hx - enx) if math.hypot(hx - enx, hy - eny) > 0.02 \
            else math.atan2(exy - eny, exx - enx)
        if c['probe'] is not None:
            cmd = self._probe_lane(c, x, y, yaw, now)
            if cmd is not None:
                return cmd
            if self.corridor is None:            # rejected: replan around it
                return 0.0, 0.0
        if c.get('straight'):
            cmd = self._gate_update(c, x, y, yaw, now)
            if cmd is not None:
                return cmd
            (enx, eny), (exx, exy) = c['entry'], c['exit']
            lane = c['lane']
            hx, hy = lane[min(len(lane) - 1, 3)]
            heading = math.atan2(hy - eny, hx - enx)
        if not c['aligned']:
            # a straight gate crossing must start ON its line: every cm off it
            # is a cm less room at the pinch
            tol = 0.02 if c.get('straight') else 0.06
            if not c['inside'] and math.hypot(enx - x, eny - y) > tol:
                # drive to the entrance along the planned (spin-safe) path
                v, w, _ = self.pursuit.command(c['approach'], x, y, yaw)
                if abs(v) < 1e-6 and abs(w) < 1e-6:
                    a = wrap(math.atan2(eny - y, enx - x) - yaw)
                    if abs(a) > 0.3:
                        return 0.0, max(-0.6, min(0.6, 1.5 * a))
                    return min(0.06, math.hypot(enx - x, eny - y)), 1.0 * a
                return min(v, 0.12), w
            err = wrap(heading - yaw)
            if abs(err) > 0.05:
                w = max(-0.6, min(0.6, 1.5 * err))
                if abs(w) < 0.15:
                    w = math.copysign(0.15, w)
                return 0.0, w
            c['aligned'] = True
            c['t_prog'] = now                    # lining up is not "stuck"
        k = c['k']
        while k + 1 < len(lane) and math.hypot(lane[k + 1][0] - x, lane[k + 1][1] - y) <= \
                math.hypot(lane[k][0] - x, lane[k][1] - y) + 0.01:
            k += 1
        c['k'] = k
        if k >= len(lane) - 1 or math.hypot(exx - x, exy - y) < 0.06:
            self.corridor = None
            self.pursuit.reset()
            return None                   # through: hand over to the path follower
        t = k
        while t + 1 < len(lane) and math.hypot(lane[t][0] - x, lane[t][1] - y) < 0.12:
            t += 1
        # the lane gives the DIRECTION (its tangent here); the sideways position comes from the
        # live scan: steer so the spare room on the left and on the right stay equal.
        ax_, ay_ = lane[max(0, k - 1)]
        tx, ty = lane[t]
        if math.hypot(tx - ax_, ty - ay_) < 0.03:
            ax_, ay_ = x, y
        tangent = math.atan2(ty - ay_, tx - ax_)
        if c.get('straight'):
            (sx, sy), (qx, qy) = lane[0], lane[-1]
            L = max(1e-6, math.hypot(qx - sx, qy - sy))
            hx, hy = (qx - sx) / L, (qy - sy) / L
            u = (x - sx) * hx + (y - sy) * hy + 0.15
            tangent = math.atan2(sy + u * hy - y, sx + u * hx - x)
        m = None if c.get('straight') else self._slack_lr()   # straight line: already optimal
        offset = 0.0 if m is None else max(-0.3, min(0.3, 5.0 * (m[0] - m[1])))
        alpha = wrap(tangent + offset - yaw)
        v = self.p['narrow_speed'] * max(0.0, math.cos(alpha)) if abs(alpha) < 0.6 else 0.0
        w = max(-0.5, min(0.5, 2.0 * alpha))
        return v, w

    def _gate_update(self, c, x, y, yaw, now):
        """Straight crossing of a gap: keep the line up to date with every new scan (objects
        close by are measured better than from the probe spot), and if a clearly better line
        turns up after the robot has started on the old one - or the robot is stuck on it -
        back straight up to the new line's start and go again (at most twice).
        """
        from .safety_filter import segment_margin, straight_crossing
        ry = c.get('reverse')
        if ry is not None:
            (sx, sy), (hx, hy) = ry['p0'], ry['dir']
            u = (x - sx) * hx + (y - sy) * hy        # position along the new line
            moved = math.hypot(x - ry['x'], y - ry['y'])
            if u > -0.05 and moved < 0.35 and now - ry['t'] < 12.0:
                return -0.05, 0.0                # straight back the way it came
            c['reverse'] = None
            c['t_prog'] = now
            c['d_best'] = 1e9
            if u > -0.05:
                # could not get back behind the start: carry on along the new
                # line from here (the follower's look-ahead pulls it over)
                c['entry'] = (sx + u * hx, sy + u * hy)
                c['aligned'] = True
            return 0.0, 0.0
        if self.scan_cache is None or self.scan_pose is None or c.get('seq') == self.scan_seq:
            return None
        c['seq'] = self.scan_seq
        px, py, fm = self.scan_cache
        scans = c.setdefault('scans', [])
        scans.append((self.scan_pose, px, py, fm))
        del scans[:-5]
        if len(scans) < 3 or c['reentries'] >= 2:
            return None
        lane = c['lane']
        # single scans scatter by +-1 cm, and the best of ~270 candidate lines on ONE scan always
        # looks a few mm better than the current line (winner's curse).
        cur = float(np.median([segment_margin(lane[0], lane[-1], *sc) for sc in scans]))
        started = c['aligned']
        stuck = started and now - c.get('t_prog', c['t0']) > self.p['gate_stuck']
        if started and cur >= 0.0 and not stuck:
            return None                       # on a line that fits: keep going
        if not started and (math.hypot(c['entry'][0] - x, c['entry'][1] - y) < 0.15
                            or now - c.get('t_switch', -1e9) < 3.0):
            return None                       # committed to this start: no dithering
        best = straight_crossing(c['orig_lane'], *scans[-1])
        if best is None:
            return None
        _, p0, p1 = best
        new = float(np.median([segment_margin(p0, p1, *sc) for sc in scans]))
        self.gate_log.append((round(now, 1), round(x, 3), round(y, 3), round(cur, 4),
                              round(new, 4), [round(float(v), 3) for v in p0 + p1],
                              bool(started), bool(stuck), c['reentries']))
        del self.gate_log[:-20]
        if new < 0.0 or new < cur + 0.005:
            return None
        if started:
            c['reentries'] += 1
            self.gate_reentries += 1
        c['t_switch'] = now
        return self._set_gate_line(c, p0, p1, x, y, yaw, now)

    def _set_gate_line(self, c, p0, p1, x, y, yaw, now):
        """Make p0 -> p1 the line to drive."""
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        hx, hy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
        n = max(2, int(L / 0.05))
        c['lane'] = [(p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n)
                     for i in range(n + 1)]
        c['entry'], c['exit'] = p0, p1
        c['approach'] = [p0]
        c['straight'] = True
        c['k'] = 0
        c['d_best'] = 1e9
        c['t_prog'] = now
        u = (x - p0[0]) * hx + (y - p0[1]) * hy
        if u <= -0.05:
            c['aligned'] = False                  # start is ahead: drive there, line up
            return None
        lat = abs(-(x - p0[0]) * hy + (y - p0[1]) * hx)
        if lat <= 0.02 and abs(wrap(math.atan2(hy, hx) - yaw)) <= 0.18:
            c['entry'] = (p0[0] + u * hx, p0[1] + u * hy)
            c['aligned'] = True
            return None
        c['aligned'] = False
        c['reverse'] = dict(p0=p0, dir=(hx, hy), x=x, y=y, t=now)
        return -0.05, 0.0

    def _probe_lane(self, c, x, y, yaw, now):
        """Before entering a narrow lane: stop a safe distance short of it, face it, and check
        it against a few fresh close-range scans (what the safety filter will judge it by).
        """
        pr = c['probe']
        (enx, eny) = c['entry']
        d = math.hypot(enx - x, eny - y)
        if pr['t0'] is None:
            if d > self.p['probe_dist']:
                v, w, _ = self.pursuit.command(c['approach'], x, y, yaw)
                if abs(v) > 1e-6 or abs(w) > 1e-6:
                    return min(v, 0.12), w
            pr['t0'] = now
            c['t0'] = c['t_prog'] = now          # probing is not "no progress"
        err = wrap(math.atan2(eny - y, enx - x) - yaw) if d > 0.05 else 0.0
        if abs(err) > 0.2:
            pr['seq'] = None
            return 0.0, max(-0.6, min(0.6, 1.5 * err))
        if self.scan_cache is not None and self.scan_pose is not None and \
                pr['seq'] != self.scan_seq:
            still = pr.get('yaw') is not None and \
                abs(wrap(self.scan_pose[2] - pr['yaw'])) < 0.02
            pr['yaw'] = self.scan_pose[2]
            if pr['seq'] is not None and still:
                from .safety_filter import lane_margin, straight_crossing
                px, py, fm = self.scan_cache
                sc = straight_crossing(c['lane'], self.scan_pose, px, py, fm)
                if sc is not None:               # a gap: best straight line through it
                    pr['m'].append(sc[0])
                    pr.setdefault('lines', []).append(sc)
                else:
                    pr['m'].append(lane_margin(c['lane'], self.scan_pose, px, py, fm))
            pr['seq'] = self.scan_seq
        if len(pr['m']) < self.p['probe_scans'] and now - pr['t0'] < self.p['probe_timeout']:
            return 0.0, 0.0
        c['probe'] = None
        c['t0'] = c['t_prog'] = now
        need = self.p['probe_min_margin_big'] if self.goal_gain >= self.p['probe_big_gain'] \
            else self.p['probe_min_margin']
        med = float(np.median(pr['m'])) if pr['m'] else None
        if med is not None:
            self.lane_log.append((round(med, 4), int(self.goal_gain), med >= need))
        if med is None or med >= need:
            lines = pr.get('lines')
            if lines and len(lines) == len(pr['m']):
                # drive the best straight line of the scan closest to the median
                _, p0, p1 = min(lines, key=lambda s: abs(s[0] - med))
                approach = list(c['approach']) + [p0]
                cmd = self._set_gate_line(c, p0, p1, x, y, yaw, now)
                if c.get('reverse') is None and not c['aligned']:
                    c['approach'] = approach
                if cmd is not None:
                    return cmd
        if med is not None and med < need:
            ax, ay = c['entry']
            bx, by = c['exit']
            self.closed_passages.append(((ax + bx) / 2, (ay + by) / 2,
                                         math.hypot(bx - ax, by - ay) / 2 + 0.1))
            self.lanes_rejected += 1
            self.status_text = 'lane at (%.2f, %.2f) too tight on close scans (%.3f m)' % (
                ax, ay, float(np.median(pr['m'])))
            self.corridor = None
            self.path = []
            self.pursuit.reset()
            self.last_plan_key = None
            return None
        return None

    def _slack_lr(self):
        """Spare room (m) beyond the rule on the left and right side of the chassis, from the
        current scan; None if nothing is close on one side.
        """
        if self.scan_cache is None:
            return None
        px, py, fm = self.scan_cache
        win = (px > R.FOOT_XMIN - 0.05) & (px < R.FOOT_XMAX + 0.15)
        thr = np.where(fm, R.CLEAR_FOREIGN, R.CLEAR_FIXED)
        slack = np.where(py > 0, py - R.FOOT_YMAX, -py + R.FOOT_YMIN) - thr
        left = win & (py > 0) & (slack < 0.12)
        right = win & (py < 0) & (slack < 0.12)
        if not left.any() or not right.any():
            return None
        return float(slack[left].min()), float(slack[right].min())

    def snapshot(self, pose):
        """Everything needed to replay a planning decision offline."""
        if self.grid is None:
            return None
        i = self.info
        return dict(grid=self.grid.reshape(i.h, i.w), res=i.res, ox=i.ox, oy=i.oy,
                    pose=np.array(pose, float), foreign=self.foreign.cells(),
                    blacklist=np.array(self.blacklist, float).reshape(-1, 3),
                    closed=np.array(self.closed_passages, float).reshape(-1, 3),
                    seen=self.seen.mask_for(i.res, i.ox, i.oy, i.w, i.h),
                    state=self.state, status=self.status_text,
                    goal=np.array(self.goal if self.goal is not None else (np.nan, np.nan),
                                  float),
                    path=np.array(self.path, float).reshape(-1, 2),
                    narrow=np.array(self.narrow if self.narrow else [], bool),
                    in_lane=self.corridor is not None,
                    legs=np.array(self.leg_posts, float).reshape(-1, 2),
                    tour=np.array(getattr(self.plan, 'tour', []) if self.plan is not None
                                  else [], float).reshape(-1, 2),
                    scan=self._scan_in_map(self.scan_pose if self.scan_pose is not None
                                           else pose),
                    scan_pose=np.array(self.scan_pose if self.scan_pose is not None
                                       else pose, float))

    def _scan_in_map(self, pose):
        """Latest scan points (x, y, is_object) in the map frame, for videos."""
        if self.scan_cache is None:
            return np.zeros((0, 3))
        px, py, fm = self.scan_cache
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.stack([pose[0] + c * px - s * py, pose[1] + s * px + c * py,
                         np.asarray(fm, float)], 1)

    def stop(self):
        self.state = self.STOPPED
        self.path = []
