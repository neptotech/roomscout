#!/usr/bin/env python3
"""Run the four real ROS nodes (safety, explorer, mission, clearance logger) against the 2D
simulator using fake rclpy (test/fake_ros). Checks the ROS glue code: topics, TF lookups,
message fields, timers, map saving, logs.
"""
import argparse
import json
import math
import os
import sys
import tempfile

import numpy as np

os.environ['ROOMSCOUT_SYNC_PLAN'] = '1'   # plan on a fake timer, not a thread

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from fake_ros.install import install, Msg  # noqa: E402

World = install()

from roomscout_autonomy import world_gen  # noqa: E402
from roomscout_autonomy.core import robot as R  # noqa: E402
import sim2d  # noqa: E402


def run(world, seed, out_root, slam_noise=0.02, verbose=True):
    World.reset()
    sdf, manifest_path, man = world_gen.write(world, seed, os.path.join(out_root, 'worlds'))
    run_name = '%s_%d' % (man['world'], seed)
    World.params = {
        'clearance_logger': dict(manifest=manifest_path, output_dir=out_root, run_name=run_name),
        'mission_node': dict(output_dir=out_root, run_name=run_name, time_limit=600.0),
        'explorer_node': dict(debug_dir=os.environ.get('NODE_SIM_DEBUG', '')),
    }
    from roomscout_autonomy.safety_node import SafetyNode
    from roomscout_autonomy.explorer_node import ExplorerNode
    from roomscout_autonomy.mission_node import MissionNode
    from roomscout_autonomy.clearance_logger import ClearanceLogger
    World.services['/slam_toolbox/save_map'] = lambda req: Msg(result=0)
    World.services['/slam_toolbox/serialize_map'] = lambda req: Msg(result=0)
    nodes = [SafetyNode(), ExplorerNode(), MissionNode(), ClearanceLogger()]

    rng = np.random.default_rng(seed)
    lidar = sim2d.Lidar(man, rng=rng)
    mapper = sim2d.Mapper(-8, -8, 8, 8)       # in the SLAM map frame (= start pose)
    sp = man['spawn']
    x, y, yaw = sp['x'], sp['y'], sp['yaw']
    cmd = {'v': 0.0, 'w': 0.0}

    def on_cmd(msg):
        cmd['v'] = getattr(msg.linear, 'x', 0.0) if isinstance(msg.linear, Msg) else 0.0
        cmd['w'] = getattr(msg.angular, 'z', 0.0) if isinstance(msg.angular, Msg) else 0.0
        if not isinstance(cmd['v'], float):
            cmd['v'] = 0.0
        if not isinstance(cmd['w'], float):
            cmd['w'] = 0.0
    World.subs.setdefault('/cmd_vel', []).append(on_cmd)
    done = {'v': False}
    World.subs.setdefault('/exploration_done', []).append(
        lambda m: done.__setitem__('v', bool(m.data)))

    def to_map(wx, wy, wyaw):
        c, s = math.cos(sp['yaw']), math.sin(sp['yaw'])
        dx, dy = wx - sp['x'], wy - sp['y']
        return c * dx + s * dy, -s * dx + c * dy, wyaw - sp['yaw']

    dt = 0.05
    step = 0
    drift = np.zeros(3)
    while World.t < 640 and not done['v']:
        World.t = round(World.t + dt, 3)
        step += 1
        # SLAM pose error: slow random walk (what the robot believes vs truth)
        drift += rng.normal(0, [slam_noise * 0.02, slam_noise * 0.02, 0.0005])
        drift = np.clip(drift, -slam_noise, slam_noise)
        mx, my, myaw = to_map(x, y, yaw)
        bx, by, byaw = mx + drift[0], my + drift[1], myaw + drift[2]
        c, s = math.cos(byaw), math.sin(byaw)
        World.tf[('map', 'base_footprint')] = (bx, by, byaw)
        World.tf[('map', 'lidar_link')] = (bx + c * R.LIDAR_X, by + s * R.LIDAR_X, byaw)
        World.tf[('base_footprint', 'lidar_link')] = (R.LIDAR_X, 0.0, 0.0)
        World.tf[('map', 'odom')] = (0.0, 0.0, 0.0)
        World.tf[('odom', 'lidar_link')] = World.tf[('map', 'lidar_link')]
        stamp = Msg(sec=int(World.t), nanosec=int((World.t % 1) * 1e9))
        if step % 2 == 0:   # 10 Hz scan
            lx = x + math.cos(yaw) * R.LIDAR_X
            ly = y + math.sin(yaw) * R.LIDAR_X
            ranges = lidar.scan(lx, ly, yaw)
            scan = Msg(ranges=list(ranges), angle_min=0.0, angle_increment=lidar.inc,
                       range_min=lidar.rmin, range_max=lidar.rmax)
            scan.header = Msg(frame_id='lidar_link', stamp=stamp)
            if step % 10 == 0:
                lmx, lmy, lmyaw = to_map(lx, ly, yaw)
                mapper.update(lmx, lmy, lmyaw, ranges, lidar.inc, lidar.rmax)
            World.publish('/scan', scan)
        if step % 20 == 0:  # 1 Hz map
            g = mapper.grid()
            m = Msg(data=g.ravel().tolist())
            m.info = Msg(resolution=mapper.res, width=mapper.w, height=mapper.h)
            m.info.origin = Msg(position=Msg(x=mapper.ox, y=mapper.oy, z=0.0),
                                orientation=Msg(x=0.0, y=0.0, z=0.0, w=1.0))
            World.publish('/map', m)
        gt = Msg()
        gt.header = Msg(stamp=stamp)
        gt.pose.pose.position = Msg(x=x, y=y, z=0.0)
        gt.pose.pose.orientation = Msg(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
        World.publish('/ground_truth/odom', gt)
        World.run_timers()
        # integrate the safety node's /cmd_vel
        x += cmd['v'] * math.cos(yaw) * dt
        y += cmd['v'] * math.sin(yaw) * dt
        yaw += cmd['w'] * dt
    # let the logger finish
    for _ in range(3):
        World.t += 1.0
        World.run_timers()
    out = os.path.join(out_root, run_name)
    import time as _t   # the mission node saves in a background thread
    for _ in range(200):
        if os.path.exists(os.path.join(out, 'mission_report.json')):
            break
        _t.sleep(0.05)
    _t.sleep(0.2)
    summ = json.load(open(os.path.join(out, 'clearance_summary.json')))
    rep = json.load(open(os.path.join(out, 'mission_report.json')))
    files = sorted(os.listdir(out))
    return summ, rep, files, nodes


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--world', default='bedroom')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default=tempfile.mkdtemp(prefix='rs_nodes_'))
    a = ap.parse_args()
    summ, rep, files, _ = run(a.world, a.seed, a.out)
    print('FILES', files)
    print('MISSION', {k: rep[k] for k in ('reason', 'sim_time', 'coverage_pct', 'saved')})
    print('CLEARANCE', summ)
