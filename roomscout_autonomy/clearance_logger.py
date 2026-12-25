"""Clearance logger: the ONLY node that uses Gazebo ground truth.

Reads the world manifest written by world_gen (exact object shapes and
classes) and the robot's true pose (/ground_truth/odom, from Gazebo's
OdometryPublisher). For every object it records the closest distance from
the chassis edge, checks the 30 cm (foreign) / 10 cm (fixed) rules and
reports collisions. Checked on every ground-truth pose (30 Hz), exact chassis
rectangle against exact shapes - no LiDAR involved.

Nothing here is fed back to the robot. The only outputs it reacts to are
/clearance/collision and /clearance/rule_break, which just end the run: on
the first rule break the mission node stops the robot and the room is marked
FAIL (parameter stop_on_rule_break, default true).

Outputs in <output_dir>/<run_name>/: clearance.csv (per object),
clearance_summary.json, clearance_trace.csv (time series).
"""
import csv
import json
import math
import os

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, String

from .core import geom2d
from .core import robot as R
from .core.evaluation import floor_coverage, map_to_world_grid, true_coverage
from .ros_util import LATCHED_QOS, MAP_QOS, yaw_from_quat


class ClearanceLogger(Node):
    def __init__(self):
        super().__init__('clearance_logger')
        self.declare_parameter('manifest', '')
        self.declare_parameter('output_dir', os.path.expanduser('~/roomscout_maps'))
        self.declare_parameter('run_name', 'run')
        self.declare_parameter('stop_on_rule_break', True)
        self.stop_on_break = bool(self.get_parameter('stop_on_rule_break').value)
        self.rule_break = None
        path = self.get_parameter('manifest').value
        with open(path) as f:
            self.man = json.load(f)
        self.spawn = self.man['spawn']
        self.out_dir = os.path.join(os.path.expanduser(self.get_parameter('output_dir').value),
                                    self.get_parameter('run_name').value)
        os.makedirs(self.out_dir, exist_ok=True)
        self.ents = [e for e in self.man['entities'] if e['cls'] in ('fixed', 'foreign')]
        self.min_d = {e['name']: float('inf') for e in self.ents}
        self.min_t = {e['name']: None for e in self.ents}
        self.viol = {e['name']: 0.0 for e in self.ents}   # seconds below the limit
        self.collision = None
        self.mode = None      # 'world' or 'relative' pose from the OdometryPublisher
        self.last_t = None
        self.map = None
        self.trace = []
        self.finished = False
        self.vel = [0.0, 0.0]
        self.prev_pose = None
        self.cmd_raw = (0.0, 0.0)
        self.cmd = (0.0, 0.0)
        self.pub_f = self.create_publisher(Float32, '/clearance/min_foreign', 10)
        self.pub_x = self.create_publisher(Float32, '/clearance/min_fixed', 10)
        self.pub_col = self.create_publisher(Bool, '/clearance/collision', 10)
        self.pub_status = self.create_publisher(String, '/clearance/status', 10)
        self.pub_break = self.create_publisher(String, '/clearance/rule_break', LATCHED_QOS)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_pose, 50)
        self.create_subscription(Twist, '/cmd_vel_raw', self.on_cmd_raw, 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, MAP_QOS)
        self.create_subscription(Bool, '/exploration_done', self.on_done, LATCHED_QOS)
        self.create_timer(1.0, self.report)
        self.get_logger().info('clearance logger: %d objects (%d foreign) from %s'
                               % (len(self.ents),
                                  sum(e['cls'] == 'foreign' for e in self.ents), path))

    def on_map(self, msg):
        self.map = msg

    def world_pose(self, msg):
        p = msg.pose.pose
        x, y, yaw = p.position.x, p.position.y, yaw_from_quat(p.orientation)
        sx, sy, syaw = self.spawn['x'], self.spawn['y'], self.spawn['yaw']
        if self.mode is None:
            # OdometryPublisher may report the pose relative to the start pose
            far = math.hypot(sx, sy) > 0.3
            self.mode = 'relative' if far and math.hypot(x, y) < 0.1 else 'world'
            self.get_logger().info('ground-truth pose mode: %s' % self.mode)
        if self.mode == 'relative':
            c, s = math.cos(syaw), math.sin(syaw)
            return sx + c * x - s * y, sy + s * x + c * y, syaw + yaw
        return x, y, yaw

    def on_pose(self, msg):
        if self.finished:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        x, y, yaw = self.world_pose(msg)
        poly = R.footprint_polygon(x, y, yaw)
        dt = 0.0 if self.last_t is None else max(0.0, min(t - self.last_t, 0.2))
        self.last_t = t
        worst_f = worst_x = float('inf')
        for e in self.ents:
            d = min((v for v in (geom2d.robot_prim_distance(poly, p) for p in e['prims'])
                     if v is not None), default=float('inf'))
            name = e['name']
            if d < self.min_d[name]:
                self.min_d[name] = d
                self.min_t[name] = t
            limit = R.CLEAR_FOREIGN if e['cls'] == 'foreign' else R.CLEAR_FIXED
            if d < limit:
                self.viol[name] += dt
                if self.rule_break is None:
                    self.rule_break = dict(object=name, cls=e['cls'], clearance=round(d, 4),
                                           limit=limit, t=round(t, 2))
                    self.get_logger().error(
                        'RULE BREAK: chassis %.3f m from %s (%s, limit %.2f m) at t=%.1f s%s'
                        % (d, name, e['cls'], limit, t,
                           ' - ending the run' if self.stop_on_break else ''))
                    if self.stop_on_break:
                        self.pub_break.publish(String(data=json.dumps(self.rule_break)))
            if e['cls'] == 'foreign':
                worst_f = min(worst_f, d)
            else:
                worst_x = min(worst_x, d)
            if d <= 0.002 and self.collision is None:
                self.collision = (name, t)
                self.get_logger().error('COLLISION with %s at t=%.1f s' % (name, t))
        self.pub_f.publish(Float32(data=float(worst_f)))
        self.pub_x.publish(Float32(data=float(worst_x)))
        self.pub_col.publish(Bool(data=self.collision is not None))
        if self.prev_pose is not None:
            pt, px, py, pyaw = self.prev_pose
            ddt = t - pt
            if ddt > 1e-3:
                v = ((x - px) * math.cos(yaw) + (y - py) * math.sin(yaw)) / ddt
                w = math.atan2(math.sin(yaw - pyaw), math.cos(yaw - pyaw)) / ddt
                a = min(1.0, ddt / 0.2)          # ~0.2 s smoothing
                self.vel[0] += a * (v - self.vel[0])
                self.vel[1] += a * (w - self.vel[1])
        self.prev_pose = (t, x, y, yaw)
        if not self.trace or t - self.trace[-1][0] >= 0.1:
            self.trace.append((round(t, 2), round(x, 3), round(y, 3), round(yaw, 3),
                               round(worst_f, 3), round(worst_x, 3),
                               round(self.vel[0], 3), round(self.vel[1], 3),
                               round(self.cmd_raw[0], 3), round(self.cmd_raw[1], 3),
                               round(self.cmd[0], 3), round(self.cmd[1], 3)))

    def on_cmd_raw(self, msg):
        self.cmd_raw = (msg.linear.x, msg.angular.z)

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)

    def summary(self):
        foreign = [e['name'] for e in self.ents if e['cls'] == 'foreign']
        fixed = [e['name'] for e in self.ents if e['cls'] == 'fixed']
        mf = min((self.min_d[n] for n in foreign), default=float('inf'))
        mx = min((self.min_d[n] for n in fixed), default=float('inf'))
        return dict(world=self.man['world'], seed=self.man['seed'],
                    min_clearance_foreign=round(mf, 3), min_clearance_fixed=round(mx, 3),
                    foreign_rule_ok=mf >= R.CLEAR_FOREIGN, fixed_rule_ok=mx >= R.CLEAR_FIXED,
                    collision=self.collision,
                    violation_seconds={k: round(v, 2) for k, v in self.viol.items() if v > 0},
                    rule_break=self.rule_break,
                    verdict=('PASS' if self.rule_break is None and self.collision is None
                             else 'FAIL'))

    def report(self):
        s = self.summary()
        txt = ('min foreign %.3f m (%s) | min fixed %.3f m (%s) | collision: %s'
               % (s['min_clearance_foreign'], 'OK' if s['foreign_rule_ok'] else 'VIOLATED',
                  s['min_clearance_fixed'], 'OK' if s['fixed_rule_ok'] else 'VIOLATED',
                  'YES' if self.collision else 'no'))
        self.pub_status.publish(String(data=txt))

    def on_done(self, msg):
        if msg.data and not self.finished:
            self.write_files()

    def write_files(self):
        self.finished = True
        s = self.summary()
        if self.map is not None:
            try:
                i = self.map.info
                bounds = (min(p['x'] for e in self.man['entities'] for p in e['prims']),
                          min(p['y'] for e in self.man['entities'] for p in e['prims']),
                          max(p['x'] for e in self.man['entities'] for p in e['prims']),
                          max(p['y'] for e in self.man['entities'] for p in e['prims']))
                g, x0, y0 = map_to_world_grid(self.map.data, i.width, i.height,
                                              i.resolution, i.origin.position.x,
                                              i.origin.position.y, self.spawn, bounds=bounds)
                s['true_coverage_pct'] = round(100 * true_coverage(self.man, g, x0, y0, 0.05), 1)
                # stricter: ALL room floor, including parts the robot may not drive near
                s['all_floor_coverage_pct'] = round(
                    100 * floor_coverage(self.man, g, x0, y0, 0.05), 1)
            except Exception as e:   # noqa: BLE001
                self.get_logger().warn('coverage evaluation failed: %s' % e)
        with open(os.path.join(self.out_dir, 'clearance_summary.json'), 'w') as f:
            json.dump(s, f, indent=1, default=str)
        with open(os.path.join(self.out_dir, 'clearance.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['object', 'class', 'limit_m', 'min_clearance_m', 'at_time_s', 'ok',
                        'seconds_below_limit'])
            for e in self.ents:
                n = e['name']
                lim = R.CLEAR_FOREIGN if e['cls'] == 'foreign' else R.CLEAR_FIXED
                d = self.min_d[n]
                w.writerow([n, e['cls'], lim, round(d, 4) if np.isfinite(d) else 'inf',
                            self.min_t[n], d >= lim, round(self.viol[n], 2)])
        with open(os.path.join(self.out_dir, 'clearance_trace.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'x', 'y', 'yaw', 'min_foreign', 'min_fixed', 'v', 'w',
                        'v_cmd_raw', 'w_cmd_raw', 'v_cmd', 'w_cmd'])
            w.writerows(self.trace)
        self.get_logger().info('CLEARANCE RESULT: %s' % json.dumps(s, default=str))


def main(args=None):
    rclpy.init(args=args)
    node = ClearanceLogger()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except RuntimeError as e:      # rclpy can fail taking a message mid-shutdown
        if rclpy.ok():
            raise
        node.get_logger().debug('ignored at shutdown: %s' % e)
    finally:
        if not node.finished:
            try:
                node.write_files()
            except Exception:   # noqa: BLE001
                pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
