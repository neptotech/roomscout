"""Mission node: tracks coverage, decides when the run is over, saves the map.

Done when (first of):
  * the explorer reports COMPLETE (no reachable frontier left),
  * the coverage estimate has not grown for stall_window (90 s): the robot is
    only chasing SLAM noise or frontiers it cannot see into,
  * sim time since start >= time_limit - save_margin (default 600 - 60 s),
  * the clearance logger reports a collision, or a RULE BREAK by ground truth
    (closer than 30 cm / 10 cm): the robot is stopped at once and the room
    ends there, marked as failed.
Then: calls slam_toolbox's save_map and serialize_map services, also writes
its own copy of the map (pgm + yaml) and a JSON report, and publishes
/exploration_done = true (latched) which stops the explorer and the
safety node.
"""
import json
import math
import os
import threading
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, String

from .core.coverage import coverage
from .ros_util import LATCHED_QOS, MAP_QOS

try:
    from slam_toolbox.srv import SaveMap, SerializePoseGraph
except ImportError:   # pragma: no cover
    SaveMap = SerializePoseGraph = None


class MissionNode(Node):
    def __init__(self):
        super().__init__('mission_node')
        self.declare_parameter('time_limit', 600.0)
        self.declare_parameter('save_margin', 60.0)
        self.declare_parameter('output_dir', os.path.expanduser('~/roomscout_maps'))
        self.declare_parameter('run_name', 'run')
        self.declare_parameter('min_runtime', 20.0)
        self.declare_parameter('exit_when_done', False)
        # finish when the coverage estimate has not grown for this long
        self.declare_parameter('stall_window', 90.0)
        self.declare_parameter('stall_delta_pct', 0.3)
        # ...unless the explorer is driving to a view that should reveal at least
        # this many unknown cells (0.25 m^2)
        self.declare_parameter('stall_ignore_target_size', 100)
        self.time_limit = float(self.get_parameter('time_limit').value)
        self.save_margin = float(self.get_parameter('save_margin').value)
        out = os.path.expanduser(self.get_parameter('output_dir').value)
        self.out_dir = os.path.join(out, self.get_parameter('run_name').value)
        os.makedirs(self.out_dir, exist_ok=True)

        self.map = None
        self.t0 = None
        self.explorer = {}
        self.collision = False
        self.done = False
        self.done_t = 0.0
        self.exit_requested = False
        self.cov = 0.0
        self.history = []

        self.pub_done = self.create_publisher(Bool, '/exploration_done', LATCHED_QOS)
        self.pub_cov = self.create_publisher(Float32, '/coverage', 10)
        self.pub_status = self.create_publisher(String, '/mission/status', LATCHED_QOS)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, MAP_QOS)
        self.create_subscription(String, '/explore/status', self.on_explorer, LATCHED_QOS)
        self.create_subscription(Bool, '/clearance/collision', self.on_collision, 10)
        self.rule_break = None
        self.create_subscription(String, '/clearance/rule_break', self.on_rule_break,
                                 LATCHED_QOS)
        cb = ReentrantCallbackGroup()
        self.cli_save = (self.create_client(SaveMap, '/slam_toolbox/save_map', callback_group=cb)
                         if SaveMap else None)
        self.cli_ser = (self.create_client(SerializePoseGraph, '/slam_toolbox/serialize_map',
                                           callback_group=cb)
                        if SerializePoseGraph else None)
        self.create_timer(1.0, self.tick, callback_group=cb)
        self.pub_done.publish(Bool(data=False))
        self.get_logger().info('mission node up: time limit %.0f s, saving to %s'
                               % (self.time_limit, self.out_dir))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_map(self, msg):
        self.map = msg

    def on_explorer(self, msg):
        try:
            self.explorer = json.loads(msg.data)
        except ValueError:
            pass

    def on_rule_break(self, msg):
        if self.done or self.rule_break is not None:
            return
        try:
            self.rule_break = json.loads(msg.data)
        except ValueError:
            self.rule_break = dict(raw=msg.data)
        # stop now, not at the next 1 Hz tick
        self.pub_done.publish(Bool(data=True))
        self.done = True
        rb = self.rule_break
        reason = ('RULE BREAK (ground truth): %.3f m from %s, limit %.2f m'
                  % (rb.get('clearance', float('nan')), rb.get('object', '?'),
                     rb.get('limit', float('nan'))))
        threading.Thread(target=self.finish, args=(reason,), daemon=True).start()

    def on_collision(self, msg):
        if msg.data:
            self.collision = True

    def elapsed(self):
        return 0.0 if self.t0 is None else self.now() - self.t0

    def tick(self):
        if self.done:
            if self.get_parameter('exit_when_done').value and not self.exit_requested \
                    and self.now() - self.done_t > 3.0:
                self.get_logger().info('exit_when_done: shutting down')
                self.exit_requested = True
            return
        if self.t0 is None:
            if self.now() <= 0.0:
                return    # waiting for /clock
            self.t0 = self.now()
        if self.map is not None:
            i = self.map.info
            self.cov, area, hole = coverage(self.map.data, i.width, i.height, i.resolution)
            self.pub_cov.publish(Float32(data=float(100.0 * self.cov)))
            self.history.append((round(self.elapsed(), 1), round(100 * self.cov, 1),
                                 round(area, 2)))
        el = self.elapsed()
        state = self.explorer.get('state', '?')
        status = dict(elapsed=round(el, 1), coverage_pct=round(100 * self.cov, 1),
                      explorer=state, time_limit=self.time_limit)
        self.pub_status.publish(String(data=json.dumps(status)))
        reason = None
        if state == 'COMPLETE' and el >= self.get_parameter('min_runtime').value:
            reason = 'explorer found no reachable frontier'
        elif el >= self.time_limit - self.save_margin:
            reason = 'time budget reached'
        elif self.collision:
            reason = 'collision reported'
        elif self.stalled(el):
            reason = 'coverage stopped growing'
        if reason:
            # saving waits on service replies, so it runs in its own thread
            # while the (single-threaded) executor keeps delivering them
            self.done = True
            threading.Thread(target=self.finish, args=(reason,), daemon=True).start()

    def stalled(self, el):
        # never cut the robot off while it heads for a substantial unexplored area
        if self.explorer.get('state') == 'EXPLORING' and \
                self.explorer.get('target_size', 0) >= \
                self.get_parameter('stall_ignore_target_size').value:
            return False
        win = float(self.get_parameter('stall_window').value)
        if el < win + 30.0 or len(self.history) < 2:
            return False
        old = [h for h in self.history if h[0] <= el - win]
        if not old:
            return False
        area_now, area_old = self.history[-1][2], old[-1][2]
        grow_pct = 100.0 * (area_now - area_old) / max(area_old, 1.0)
        return grow_pct < float(self.get_parameter('stall_delta_pct').value)

    def finish(self, reason):
        self.done = True
        # exit_when_done counts from the END of saving (set below); until then
        # use a time far in the future so the node cannot quit mid-save
        self.done_t = float('inf')
        self.get_logger().info('MISSION DONE (%s) after %.1f s sim time, coverage %.1f%%'
                               % (reason, self.elapsed(), 100 * self.cov))
        # stop the robot first
        self.pub_done.publish(Bool(data=True))
        saved = {}
        base = os.path.join(self.out_dir, 'map')
        if self.cli_save is not None and self.cli_save.wait_for_service(timeout_sec=5.0):
            # slam_toolbox runs nav2's map_saver, which sometimes misses the
            # latched /map on the first try: retry a few times
            for attempt in range(1, 4):
                req = SaveMap.Request()
                req.name.data = base
                res = self.wait(self.cli_save.call_async(req), 15.0)
                saved['slam_toolbox_save_map'] = res
                saved['save_attempts'] = attempt
                if res == '0':
                    break
                self.get_logger().warn('save_map attempt %d returned %s, retrying'
                                       % (attempt, res))
                time.sleep(2.0)
        else:
            self.get_logger().warn('slam_toolbox/save_map not available')
        if self.cli_ser is not None and self.cli_ser.wait_for_service(timeout_sec=2.0):
            req = SerializePoseGraph.Request()
            req.filename = os.path.join(self.out_dir, 'posegraph')
            saved['slam_toolbox_serialize'] = self.wait(self.cli_ser.call_async(req), 15.0)
        if self.map is not None:
            write_map(self.map, os.path.join(self.out_dir, 'map_raw'))
            saved['map_raw'] = True
            if saved.get('slam_toolbox_save_map') != '0':
                # slam_toolbox's map_saver failed every attempt: still deliver map.*
                write_map(self.map, base)
                saved['map_written_by_mission_node'] = True
                self.get_logger().warn('slam_toolbox save_map failed; wrote %s.pgm/.yaml '
                                       'from /map instead' % base)
        report = dict(reason=reason, sim_time=round(self.elapsed(), 1),
                      coverage_pct=round(100 * self.cov, 1), explorer=self.explorer,
                      saved=saved, coverage_history=self.history)
        with open(os.path.join(self.out_dir, 'mission_report.json'), 'w') as f:
            json.dump(report, f, indent=1, default=str)
        self.get_logger().info('map + report written to %s' % self.out_dir)
        self.done_t = self.now()
        self.pub_status.publish(String(data=json.dumps(dict(done=True, reason=reason,
                                                            coverage_pct=report['coverage_pct'],
                                                            out_dir=self.out_dir))))

    def wait(self, fut, timeout):
        t_end = time.time() + timeout
        while rclpy.ok() and not fut.done() and time.time() < t_end:
            time.sleep(0.05)
        if not fut.done():
            return 'timeout'
        try:
            res = fut.result()
            return str(getattr(res, 'result', 'ok'))
        except Exception as e:   # noqa: BLE001
            return 'error: %s' % e


def write_map(msg, base):
    """Write an OccupancyGrid as map_server style pgm + yaml."""
    i = msg.info
    g = np.asarray(msg.data, dtype=np.int16).reshape(i.height, i.width)
    img = np.full(g.shape, 205, dtype=np.uint8)
    img[(g >= 0) & (g < 25)] = 254
    img[g >= 65] = 0
    img = np.flipud(img)
    with open(base + '.pgm', 'wb') as f:
        f.write(b'P5\n%d %d\n255\n' % (i.width, i.height))
        f.write(img.tobytes())
    q = i.origin.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    with open(base + '.yaml', 'w') as f:
        f.write('image: %s.pgm\nmode: trinary\nresolution: %.4f\norigin: [%.4f, %.4f, %.4f]\n'
                'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n'
                % (os.path.basename(base), i.resolution, i.origin.position.x,
                   i.origin.position.y, yaw))


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    # single-threaded on purpose: rclpy's MultiThreadedExecutor busy-spins a
    # whole CPU core (measured ~100% for this tiny node)
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)
    try:
        # spin until the node asks to exit (exit_when_done) or ROS shuts down;
        # the launch file then closes everything when this process ends
        while rclpy.ok() and not node.exit_requested:
            ex.spin_once(timeout_sec=0.2)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
