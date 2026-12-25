"""Explorer node: frontier-based exploration on the live SLAM map.

Subscribes /map (slam_toolbox), /scan; uses TF map -> base_footprint.
Publishes raw velocity commands on /cmd_vel_raw (filtered by the safety
node), plus /explore/path, /explore/goal, /explore/markers and
/explore/status (JSON) for RViz and the mission node.
No ground truth is used here.
"""
import json
import math
import os
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, ColorRGBA, Float32MultiArray, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .core import robot as R
from .core.explorer_core import ExplorerCore
from .ros_util import LATCHED_QOS, MAP_QOS, SCAN_QOS, lookup_pose2d, pt, quat_from_yaw, scan_pose2d


class ExplorerNode(Node):
    def __init__(self):
        super().__init__('explorer_node')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('control_rate', 10.0)
        self.declare_parameter('plan_period', 1.0)
        self.declare_parameter('start_delay', 3.0)
        self.declare_parameter('debug_dir', '')
        self.declare_parameter('debug_period', 1.0)  # s between snapshots (videos)
        self.map_frame = self.get_parameter('map_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.odom_frame = self.get_parameter('odom_frame').value

        self.core = ExplorerCore()
        self.lock = threading.Lock()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.have_map = False
        self.t_start = None
        self.done = False
        self.plan_times = []
        self.last_ctrl = None
        self.last_scan_t = -1.0
        self.last_snap = -1e9

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel_raw', 10)
        self.pub_path = self.create_publisher(Path, '/explore/path', 1)
        self.pub_goal = self.create_publisher(PoseStamped, '/explore/goal', 1)
        self.pub_markers = self.create_publisher(MarkerArray, '/explore/markers', 1)
        self.pub_status = self.create_publisher(String, '/explore/status', LATCHED_QOS)
        # recognised furniture legs, for the safety node (10 cm rule there too)
        self.pub_legs = self.create_publisher(Float32MultiArray, '/explore/furniture_legs',
                                              LATCHED_QOS)
        self.legs_sent = -1

        sensors = MutuallyExclusiveCallbackGroup()
        planning = MutuallyExclusiveCallbackGroup()
        control = MutuallyExclusiveCallbackGroup()
        self.create_subscription(OccupancyGrid, '/map', self.on_map, MAP_QOS,
                                 callback_group=sensors)
        self.create_subscription(LaserScan, '/scan', self.on_scan, SCAN_QOS,
                                 callback_group=sensors)
        self.create_subscription(Bool, '/exploration_done', self.on_done, LATCHED_QOS,
                                 callback_group=sensors)
        self.stop_evt = threading.Event()
        if os.environ.get('ROOMSCOUT_SYNC_PLAN'):        # test harness hook
            self.create_timer(self.get_parameter('plan_period').value, self.plan_tick,
                              callback_group=planning)
        else:
            self.plan_thread = threading.Thread(target=self.plan_loop, daemon=True)
            self.plan_thread.start()
        self.create_timer(1.0 / self.get_parameter('control_rate').value, self.control_tick,
                          callback_group=control)
        self.get_logger().info('explorer node up')

    # ------------------------------------------------------------ callbacks
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_done(self, msg):
        if msg.data and not self.done:
            self.done = True
            with self.lock:
                self.core.stop()
            self.pub_cmd.publish(Twist())
            self.get_logger().info('exploration_done received: stopping')

    def on_map(self, msg):
        i = msg.info
        with self.lock:
            self.core.set_map(np.asarray(msg.data, dtype=np.int16), i.resolution,
                              i.origin.position.x, i.origin.position.y, i.width, i.height)
        self.have_map = True

    def on_scan(self, msg):
        # 5 Hz is plenty for object memory; the safety node still uses every scan
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t - self.last_scan_t < 0.19:
            return
        self.last_scan_t = t
        pose = scan_pose2d(self.tf, self.map_frame, self.odom_frame, msg.header.frame_id,
                           rclpy.time.Time.from_msg(msg.header.stamp))
        if pose is None:
            return
        with self.lock:
            self.core.process_scan(np.asarray(msg.ranges, dtype=float), msg.angle_min,
                                   msg.angle_increment, msg.range_min, msg.range_max, pose)

    def robot_pose(self):
        return lookup_pose2d(self.tf, self.map_frame, self.base_frame)

    # ------------------------------------------------------------ timers
    def plan_loop(self):
        period = float(self.get_parameter('plan_period').value)
        while rclpy.ok() and not self.stop_evt.is_set():
            t0 = time.monotonic()
            try:
                self.plan_tick()
            except Exception as e:   # noqa: BLE001  (keep planning alive)
                self.get_logger().error('planning failed: %r' % (e,),
                                        throttle_duration_sec=5.0)
            self.stop_evt.wait(max(0.05, period - (time.monotonic() - t0)))

    def plan_tick(self):
        if not self.have_map or self.done:
            return
        pose = self.robot_pose()
        if pose is None:
            return
        with self.lock:
            prev_state = self.core.state
            prev_goal = self.core.goal
            inputs = self.core.plan_inputs(pose, self.now())
        if inputs is not None:
            # the slow part runs WITHOUT the lock, so control keeps going at 10 Hz
            t0, c0 = time.monotonic(), time.thread_time()
            res, _ = self.core.planner.plan(**inputs)
            dt, cpu = time.monotonic() - t0, time.thread_time() - c0
            self.plan_times.append(dt)
            if dt > 0.5:
                # cpu << elapsed means the planner was waiting for the CPU or the
                # Python lock (other threads / Gazebo), not doing heavy work
                self.get_logger().warn('planning took %.2f s (%.2f s of it computing)'
                                       % (dt, cpu))
            with self.lock:
                self.core.apply_plan(res, self.now())
        with self.lock:
            core = self.core
            if core.goal is not None and (prev_goal is None or math.hypot(
                    core.goal[0] - prev_goal[0], core.goal[1] - prev_goal[1]) > 0.3):
                self.get_logger().info('new goal (%.2f, %.2f) -> frontier (%.2f, %.2f), '
                                       'path %d cells'
                                       % (core.goal[0], core.goal[1],
                                          core.target[0] if core.target else float('nan'),
                                          core.target[1] if core.target else float('nan'),
                                          len(core.path)))
            if core.state != prev_state:
                self.get_logger().info('state %s -> %s %s'
                                       % (prev_state, core.state, core.status_text))
            snap = None
            if self.get_parameter('debug_dir').value and (
                    core.state != prev_state or
                    self.now() - self.last_snap >= self.get_parameter('debug_period').value):
                snap = core.snapshot(pose)
                self.last_snap = self.now()
            path = list(core.path)
            goal = core.goal
            plan = core.plan
            fcells = core.foreign.cells()
            struct = core.structure
            posts = list(core.leg_posts)
            legs = None
            if core.legs_version != self.legs_sent:
                self.legs_sent = core.legs_version
                legs = [float(v) for p in core.leg_posts for v in p]
                self.get_logger().info('furniture legs recognised: %d posts'
                                       % len(core.leg_posts))
            status = dict(state=core.state, goal=goal,
                          frontier_cells=plan.frontier_cells if plan else -1,
                          reachable_frontiers=plan.reachable_frontiers if plan else -1,
                          goals_reached=core.goals_reached, goals_failed=core.goals_failed,
                          blacklist=len(core.blacklist),
                          goal_changes=core.goal_changes,
                          lane_probes=list(core.lane_log),
                          gate_reentries=core.gate_reentries,
                          gate_log=list(core.gate_log),
                          furniture_legs=len(core.leg_posts),
                          target_size=core.target_size if core.goal is not None else 0,
                          plan_time_max=round(max(self.plan_times or [0.0]), 2),
                          plan_time_avg=round(sum(self.plan_times[-30:])
                                              / max(1, len(self.plan_times[-30:])), 2))
        if snap is not None:
            self.save_snapshot(snap)
        if legs is not None:
            self.pub_legs.publish(Float32MultiArray(data=legs))
        blobs = core.foreign.blobs(cells=fcells)    # outside the lock
        status['foreign_objects'] = len(blobs)
        self.pub_status.publish(String(data=json.dumps(status, default=float)))
        self.publish_plan(path, goal)
        self.publish_markers(plan, blobs, struct, posts)

    def control_tick(self):
        if self.done:
            return
        if self.t_start is None:
            self.t_start = self.now()
        delay = self.get_parameter('start_delay').value
        if not self.have_map or self.now() - self.t_start < delay:
            return
        pose = self.robot_pose()
        if pose is None:
            self.pub_cmd.publish(Twist())
            self.get_logger().warn('no map->base_footprint transform', throttle_duration_sec=5.0)
            return
        t = time.monotonic()
        if self.last_ctrl is not None and t - self.last_ctrl > 0.5:
            self.get_logger().warn('control loop was blocked for %.2f s' % (t - self.last_ctrl),
                                   throttle_duration_sec=5.0)
        self.last_ctrl = t
        with self.lock:
            v, w = self.core.step(pose, self.now())
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.pub_cmd.publish(cmd)

    def save_snapshot(self, snap):
        d = os.path.expanduser(self.get_parameter('debug_dir').value)
        try:
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, 'explorer_%07.1f.npz' % self.now()), **snap)
        except Exception as e:   # noqa: BLE001  (debug output must never stop the robot)
            self.get_logger().warn('snapshot failed: %s' % e, throttle_duration_sec=30.0)

    # ------------------------------------------------------------ viz
    def publish_plan(self, path, goal):
        stamp = self.get_clock().now().to_msg()
        msg = Path()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = stamp
        for (x, y) in path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position = pt(x, y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.pub_path.publish(msg)
        if goal is not None:
            g = PoseStamped()
            g.header = msg.header
            g.pose.position = pt(goal[0], goal[1])
            yaw = 0.0
            if len(path) >= 2:
                yaw = math.atan2(path[-1][1] - path[-2][1], path[-1][0] - path[-2][0])
            g.pose.orientation = quat_from_yaw(yaw)
            self.pub_goal.publish(g)

    def publish_markers(self, plan, blobs, struct, posts=()):
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        mid = 0
        # frontier clusters: green = reachable, grey = not reachable
        if plan is not None:
            for (x, y, size, ok) in plan.clusters:
                m = Marker()
                m.header.frame_id = self.map_frame
                m.header.stamp = stamp
                m.ns = 'frontiers'
                m.id = mid
                mid += 1
                m.type = Marker.SPHERE
                m.pose.position = pt(x, y, 0.05)
                m.pose.orientation.w = 1.0
                s = 0.08 + min(size, 100) * 0.002
                m.scale.x = m.scale.y = m.scale.z = s
                m.color = (ColorRGBA(r=0.1, g=0.9, b=0.2, a=0.9) if ok
                           else ColorRGBA(r=0.5, g=0.5, b=0.5, a=0.6))
                arr.markers.append(m)

        def ring(x, y, rr, color):
            nonlocal mid
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = stamp
            m.ns = 'keepout'
            m.id = mid
            mid += 1
            m.type = Marker.LINE_STRIP
            m.pose.orientation.w = 1.0
            m.scale.x = 0.01
            m.color = color
            m.points = [pt(x + rr * math.cos(a), y + rr * math.sin(a), 0.02)
                        for a in np.linspace(0, 2 * math.pi, 33)]
            arr.markers.append(m)

        # recognised furniture legs: blue, 10 cm ring
        for (x, y) in posts:
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = stamp
            m.ns = 'furniture_legs'
            m.id = mid
            mid += 1
            m.type = Marker.CYLINDER
            m.pose.position = pt(x, y, 0.15)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.04
            m.scale.z = 0.3
            m.color = ColorRGBA(r=0.1, g=0.3, b=1.0, a=0.8)
            arr.markers.append(m)
            ring(x, y, 0.02 + R.CLEAR_FIXED, ColorRGBA(r=0.1, g=0.3, b=1.0, a=0.8))
        # foreign objects with their 30 cm keep-out ring
        for (x, y, r) in blobs:
            if struct.contains(np.array([x]), np.array([y]))[0]:
                continue
            if any(math.hypot(x - px, y - py) < r + 0.05 for (px, py) in posts):
                continue
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = stamp
            m.ns = 'foreign_objects'
            m.id = mid
            mid += 1
            m.type = Marker.CYLINDER
            m.pose.position = pt(x, y, 0.15)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 2 * r
            m.scale.z = 0.3
            m.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.7)
            arr.markers.append(m)
            ring(x, y, r + R.CLEAR_FOREIGN, ColorRGBA(r=1.0, g=0.2, b=0.0, a=0.6))
        self.pub_markers.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = ExplorerNode()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except RuntimeError:           # rclpy can fail taking a message mid-shutdown
        if rclpy.ok():
            raise
    finally:
        try:
            node.pub_cmd.publish(Twist())
        except Exception:
            pass
        node.stop_evt.set()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
