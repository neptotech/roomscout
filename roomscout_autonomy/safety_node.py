"""Safety node: /scan + /cmd_vel_raw -> /cmd_vel.

Every command is checked against the latest LiDAR scan by predicting the
chassis rectangle 0.8 s ahead. Scan points are split into
  * foreign (small isolated segments, 30 cm rule) and
  * fixed (walls/furniture, 10 cm rule),
using the same classifier as the explorer, plus the SLAM map to recognise
large structures (so door jambs are not treated as loose objects).
The command is scaled down until the predicted clearance stays above the
limit (+ margin); if the robot is already too close, only motions that do
not reduce clearance pass. Stale commands (> 0.5 s) become a stop.
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, ColorRGBA, Float32, Float32MultiArray, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .core import robot as R
from .core.perception import LABEL_FOREIGN, ScanClassifier, StructureLookup, near_any
from .core.safety_filter import SafetyFilter
from .ros_util import LATCHED_QOS, MAP_QOS, SCAN_QOS, lookup_pose2d, pt, scan_pose2d


class SafetyNode(Node):
    def __init__(self):
        super().__init__('safety_node')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('cmd_timeout', 0.5)
        self.declare_parameter('rate', 20.0)
        self.base_frame = self.get_parameter('base_frame').value
        self.odom_frame = self.get_parameter('odom_frame').value
        self.map_frame = self.get_parameter('map_frame').value
        self.cmd_timeout = self.get_parameter('cmd_timeout').value

        self.classifier = ScanClassifier()
        self.filter = SafetyFilter()
        self.structure = StructureLookup()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)

        self.points = None      # (px, py, foreign) in base frame
        self.lidar_offset = None
        self.cmd = (0.0, 0.0)
        self.cmd_time = None
        self.done = False
        self.last_state = ''
        self.last_tick = None

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_state = self.create_publisher(String, '/safety/state', 10)
        self.pub_clear = self.create_publisher(Float32, '/safety/min_margin', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/safety/markers', 1)
        self.create_subscription(LaserScan, '/scan', self.on_scan, SCAN_QOS)
        self.create_subscription(Twist, '/cmd_vel_raw', self.on_cmd, 10)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, MAP_QOS)
        self.create_subscription(Bool, '/exploration_done', self.on_done, LATCHED_QOS)
        # furniture legs recognised by the explorer (x0, y0, x1, y1, ... in map)
        self.legs = np.zeros((0, 2))
        self.create_subscription(Float32MultiArray, '/explore/furniture_legs', self.on_legs,
                                 LATCHED_QOS)
        self.create_timer(1.0 / self.get_parameter('rate').value, self.tick)
        self.create_timer(0.5, self.publish_zone)
        self.get_logger().info('safety node up: foreign stop %.3f m, fixed stop %.3f m'
                               % (self.filter.stop_foreign, self.filter.stop_fixed))

    def on_legs(self, msg):
        self.legs = np.asarray(msg.data, float).reshape(-1, 2)

    def on_done(self, msg):
        if msg.data and not self.done:
            self.done = True
            self.get_logger().info('exploration done: holding the robot still')

    def on_map(self, msg):
        i = msg.info
        self.structure.update(msg.data, i.resolution, i.origin.position.x, i.origin.position.y,
                              i.width, i.height)

    def on_scan(self, msg):
        if self.lidar_offset is None:
            off = lookup_pose2d(self.tf, self.base_frame, msg.header.frame_id)
            if off is None:
                return
            self.lidar_offset = off
        labels, xs, ys, _ = self.classifier.classify(
            msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
        valid = labels > 0
        foreign = labels == LABEL_FOREIGN
        if foreign.any() and (self.structure.mask is not None or len(self.legs)):
            pose = scan_pose2d(self.tf, self.map_frame, self.odom_frame, msg.header.frame_id,
                               rclpy.time.Time.from_msg(msg.header.stamp),
                               timeout=0.0, fallback_latest=True)
            if pose is not None:
                c, s = math.cos(pose[2]), math.sin(pose[2])
                wx = pose[0] + c * xs - s * ys
                wy = pose[1] + s * xs + c * ys
                foreign &= ~self.structure.contains(wx, wy)
                if len(self.legs):
                    foreign &= ~near_any(wx, wy, self.legs, 0.06)
        ox, oy, oyaw = self.lidar_offset
        c, s = math.cos(oyaw), math.sin(oyaw)
        # clearances are judged on the noise-smoothed points (see smooth_ranges)
        xs = getattr(self.classifier, 'xs_s', xs)
        ys = getattr(self.classifier, 'ys_s', ys)
        bx = ox + c * xs - s * ys
        by = oy + s * xs + c * ys
        self.points = (bx[valid], by[valid], foreign[valid])

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)
        self.cmd_time = self.get_clock().now()
        self.tick()

    def tick(self):
        t = time.monotonic()
        if self.last_tick is not None and t - self.last_tick > 0.3:
            self.get_logger().warn('safety loop stalled for %.2f s' % (t - self.last_tick),
                                   throttle_duration_sec=2.0)
        self.last_tick = t
        out = Twist()
        state = 'NO_SCAN'
        margin = float('nan')
        now = self.get_clock().now()
        fresh = (self.cmd_time is not None
                 and (now - self.cmd_time).nanoseconds * 1e-9 < self.cmd_timeout)
        if self.done:
            state = 'DONE'
        elif self.points is not None:
            v, w = self.cmd if fresh else (0.0, 0.0)
            v = max(-R.MAX_LIN, min(R.MAX_LIN, v))
            w = max(-R.MAX_ANG, min(R.MAX_ANG, w))
            v2, w2, state, margin = self.filter.filter(*self.points, v, w)
            out.linear.x = float(v2)
            out.angular.z = float(w2)
        self.pub_cmd.publish(out)
        if state != self.last_state and state in ('STOP', 'LIMITED'):
            self.get_logger().debug('safety: %s (margin %.3f)' % (state, margin))
        self.last_state = state
        self.pub_state.publish(String(data=state))
        if margin == margin:
            self.pub_clear.publish(Float32(data=float(margin)))

    def publish_zone(self):
        """Footprint, 10 cm and 30 cm zones around the chassis edge (RViz)."""
        arr = MarkerArray()
        specs = [(0, 0.0, ColorRGBA(r=0.1, g=0.1, b=0.1, a=1.0), 0.01),
                 (1, R.CLEAR_FIXED, ColorRGBA(r=1.0, g=0.6, b=0.0, a=0.9), 0.008),
                 (2, R.CLEAR_FOREIGN, ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.9), 0.012)]
        for mid, off, col, width in specs:
            m = Marker()
            m.header.frame_id = self.base_frame
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'safety_zone'
            m.id = mid
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = width
            m.color = col
            m.pose.orientation.w = 1.0
            m.points = rounded_rect(off)
            arr.markers.append(m)
        self.pub_markers.publish(arr)


def rounded_rect(off, n=8):
    """Outline at distance `off` from the chassis rectangle."""
    x0, x1, y0, y1 = R.FOOT_XMIN, R.FOOT_XMAX, R.FOOT_YMIN, R.FOOT_YMAX
    pts = []
    corners = [((x1, y0), -math.pi / 2), ((x1, y1), 0.0), ((x0, y1), math.pi / 2),
               ((x0, y0), math.pi)]
    for (cx, cy), a0 in corners:
        for k in range(n + 1):
            a = a0 + (math.pi / 2) * k / n
            pts.append(pt(cx + off * math.cos(a), cy + off * math.sin(a), 0.02))
    pts.append(pts[0])
    return pts


def main(args=None):
    rclpy.init(args=args)
    node = SafetyNode()
    try:
        rclpy.spin(node)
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
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
