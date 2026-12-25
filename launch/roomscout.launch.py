"""RoomScout: one command, fully autonomous.

    ros2 launch roomscout_autonomy roomscout.launch.py world:=bedroom seed:=42

Arguments
  world        living_room | bedroom | kitchen | baby_room   (default bedroom)
  seed         integer, decides floor objects + start pose     (default 42)
  gui          true/false  Gazebo GUI (false = headless server) (default true)
  rviz         true/false                                       (default true)
  time_limit   sim seconds per room                             (default 600)
  output_dir   where maps and logs go                           (default ~/roomscout_maps)
  x, y, yaw    optional fixed start pose (world frame); empty = seed-chosen
  lidar_noise  LiDAR range noise stddev in m                    (default 0.01)
  exit_when_done  true: close everything once the map and report are saved (default true)
  report       true/false  overview PNGs + MP4 of the run into its folder (default true)
  document     true/false  save TF tree + node graph into the run folder   (default true)
  graph        true/false  also open rqt_graph next to RViz                (default false)
"""
import os
import time

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = 'roomscout_autonomy'


def setup(context):
    import json
    from roomscout_autonomy import world_gen

    world = LaunchConfiguration('world').perform(context)
    seed = int(LaunchConfiguration('seed').perform(context))
    gui = LaunchConfiguration('gui').perform(context).lower() == 'true'
    out_dir = os.path.expanduser(LaunchConfiguration('output_dir').perform(context))
    time_limit = float(LaunchConfiguration('time_limit').perform(context))
    noise = LaunchConfiguration('lidar_noise').perform(context)

    gen_dir = os.path.join('/tmp', 'roomscout_worlds')
    sdf, manifest_path, man = world_gen.write(world, seed, gen_dir)
    spawn = dict(man['spawn'])
    for key in ('x', 'y', 'yaw'):
        v = LaunchConfiguration(key).perform(context)
        if v.strip():
            spawn[key] = float(v)
    if spawn != man['spawn']:
        man['spawn'] = spawn
        with open(manifest_path, 'w') as f:
            json.dump(man, f, indent=1)
    run_name = '%s_seed%d_%s' % (man['world'], seed, time.strftime('%Y%m%d_%H%M%S'))
    n_obj = sum(1 for e in man['entities'] if e['cls'] == 'foreign')

    share = get_package_share_directory(PKG)
    tb3_share = get_package_share_directory('turtlebot3_description')
    robot_desc = xacro.process_file(os.path.join(share, 'urdf', 'roomscout_burger.urdf.xacro'),
                                    mappings={'lidar_noise': noise}).toxml()
    sim = {'use_sim_time': True}

    gz_args = ('-r -v 2 ' if gui else '-s -r -v 2 --headless-rendering ') + sdf
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items())

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')),
        launch_arguments={'slam_params_file': os.path.join(share, 'config', 'slam_toolbox.yaml'),
                          'use_sim_time': 'true'}.items())

    common = dict(output='screen', parameters=[sim])
    exit_when_done = LaunchConfiguration('exit_when_done').perform(context).lower() == 'true'
    mission = Node(package=PKG, executable='mission_node', output='screen',
                   parameters=[{'use_sim_time': True, 'time_limit': time_limit,
                                'output_dir': out_dir, 'run_name': run_name,
                                'exit_when_done': exit_when_done}])
    extra = []
    run_dir = os.path.join(out_dir, run_name)
    if LaunchConfiguration('document').perform(context).lower() == 'true':
        # Docs for free: TF tree, node graph and node/topic lists. view_frames is
        # retried until slam_toolbox's map frame shows up.
        cmd = ('mkdir -p "{d}" && cd "{d}" && for i in 1 2 3 4; do '
               'ros2 run tf2_tools view_frames -o tf_tree; '
               'grep -q \'"map"\' tf_tree.gv && break; sleep 15; done; '
               'ros2 run roomscout_autonomy graph_snapshot .').format(d=run_dir)
        extra.append(TimerAction(period=30.0, actions=[
            ExecuteProcess(cmd=['bash', '-c', cmd], output='log')]))
    shutdown = [LogInfo(msg='RoomScout finished, closing everything'),
                EmitEvent(event=Shutdown(reason='mission done'))]
    if LaunchConfiguration('report').perform(context).lower() == 'true':
        # After the mission has saved everything: overview/map/timeline/rule-boundary
        # PNGs and the run video, written into the run folder. Ground truth is only read here.
        tools = os.path.join(share, 'tools')
        cmd = ('while [ ! -f "{d}/mission_report.json" ]; do sleep 2; done; sleep 3; '
               'echo "making the run report and video in {d} ..."; '
               'python3 {t}/run_report.py "{d}" -o "{d}"; '
               'python3 {t}/reach_report.py "{d}" -o "{d}/rule_boundaries.png"; '
               'echo "rendering the run video, about a minute; the windows close after it"; '
               'python3 {t}/run_video.py "{d}"; echo "report done: {d}"')
        cmd = cmd.format(d=run_dir, t=tools)
        report = ExecuteProcess(cmd=['bash', '-c', cmd], output='screen')
        extra.append(report)
        if exit_when_done:
            extra.append(RegisterEventHandler(OnProcessExit(target_action=report,
                                                            on_exit=shutdown)))
    elif exit_when_done:
        extra.append(RegisterEventHandler(OnProcessExit(target_action=mission,
                                                        on_exit=shutdown)))
    return extra + [
        LogInfo(msg='RoomScout: world=%s seed=%d floor_objects=%d start=(%.2f, %.2f, %.2f) '
                    'run=%s' % (man['world'], seed, n_obj, spawn['x'], spawn['y'],
                                spawn['yaw'], run_name)),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH',
                               os.path.dirname(tb3_share) + os.pathsep
                               + os.environ.get('GZ_SIM_RESOURCE_PATH', '')),
        gazebo,
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': robot_desc, 'use_sim_time': True}]),
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-name', 'roomscout', '-topic', 'robot_description',
                        '-x', str(spawn['x']), '-y', str(spawn['y']), '-z', '0.01',
                        '-Y', str(spawn['yaw'])]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             parameters=[{'config_file': os.path.join(share, 'config', 'bridge.yaml'),
                          'use_sim_time': True}]),
        TimerAction(period=3.0, actions=[slam]),
        Node(package=PKG, executable='safety_node', **common),
        TimerAction(period=4.0, actions=[
            Node(package=PKG, executable='explorer_node', output='screen',
                 parameters=[sim, {'debug_dir': os.path.join(out_dir, run_name,
                                                             'explorer_debug')}]),
            mission,
        ]),
        Node(package=PKG, executable='clearance_logger', output='screen',
             parameters=[{'use_sim_time': True, 'manifest': manifest_path,
                          'output_dir': out_dir, 'run_name': run_name}]),
        Node(package='rviz2', executable='rviz2', output='log',
             arguments=['-d', os.path.join(share, 'config', 'roomscout.rviz')],
             parameters=[sim], condition=IfCondition(LaunchConfiguration('rviz'))),
        TimerAction(period=10.0, actions=[
            Node(package='rqt_graph', executable='rqt_graph', output='log',
                 condition=IfCondition(LaunchConfiguration('graph')))]),
    ]


def generate_launch_description():
    args = [
        DeclareLaunchArgument('world', default_value='bedroom',
                              description='living_room | bedroom | kitchen | baby_room'),
        DeclareLaunchArgument('seed', default_value='42'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('time_limit', default_value='600.0'),
        DeclareLaunchArgument('output_dir', default_value='~/roomscout_maps'),
        DeclareLaunchArgument('x', default_value=''),
        DeclareLaunchArgument('y', default_value=''),
        DeclareLaunchArgument('yaw', default_value=''),
        DeclareLaunchArgument('lidar_noise', default_value='0.01'),
        DeclareLaunchArgument('exit_when_done', default_value='true',
                              description='close everything once the map and report are saved'),
        DeclareLaunchArgument('report', default_value='true',
                              description='write overview PNGs and the run video when done'),
        DeclareLaunchArgument('document', default_value='true',
                              description='save tf_tree.pdf and node_graph.png'),
        DeclareLaunchArgument('graph', default_value='false',
                              description='open rqt_graph as well'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=setup)])
