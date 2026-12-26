# RoomScout: Safe Autonomous Room Mapping
Mean Mechanics (Robotics Club, IIT Gandhinagar)

Submission:
[Demo Video](https://youtu.be/AFIMBAxW1GY), Dockerfile in root; README covers model credit/modifications; RViz config in config/; rqt_graph and TF tree in docs/)

A TurtleBot3 Burger with a noisy 360° LiDAR is dropped somewhere in a room it has never seen.
It explores on its own, builds a 2D map with slam_toolbox, keeps at least 30 cm from loose
floor objects and 10 cm from walls and furniture, decides when it is done, saves the map and
stops. No teleop, no clicked goals, no pre-built maps, and no ground truth in the driving loop.

```bash
ros2 launch roomscout_autonomy roomscout.launch.py world:=bedroom seed:=42
```

| | |
|---|---|
| ROS 2 | Jazzy |
| Simulator | Gazebo Harmonic (gz-sim 8), `ros_gz_bridge` |
| SLAM | slam_toolbox, online async |
| Planning | own exploration planner and path follower (Nav2 not used) |
| Robot | TurtleBot3 Burger (ROBOTIS), modified, see [Robot model](#robot-model) |

Demo video: *add link here*

## Results

Final run on the submitted code, both seeds, all four rooms, headless Gazebo on a laptop
with integrated Radeon graphics. Every number below comes from the clearance logger, which measures
the true chassis rectangle against the true object shapes 30 times a second.

| Room | Seed | Floor mapped | Closest to a loose object | Closest to wall/furniture | Sim time | Verdict |
|---|---|---|---|---|---|---|
| Living room | 1 | 95.0 % | 0.318 m | 0.184 m | 186 s | PASS |
| Bedroom | 1 | 93.4 % | 0.330 m | 0.184 m | 164 s | PASS |
| Kitchen | 1 | 93.6 % | 0.330 m | 0.144 m | 106 s | PASS |
| Baby room | 1 | 95.8 % | 0.335 m | 0.122 m | 120 s | PASS |
| Living room | 42 | 94.6 % | 0.420 m | 0.211 m | 111 s | PASS |
| Bedroom | 42 | 93.2 % | 0.322 m | 0.160 m | 106 s | PASS |
| Kitchen | 42 | 92.6 % | 0.345 m | 0.162 m | 108 s | PASS |
| Baby room | 42 | 93.3 % | 0.326 m | 0.142 m | 126 s | PASS |

No collisions and no rule breaks in any run. Every room ended because the explorer found
nothing left it could legally see, well inside the 10 minute limit.

"Floor mapped" is the share of the floor the robot could legally get close to that ended up
known in the SLAM map. Most of the remaining few percent is a thin rim along walls and furniture
(5 cm map cells) and small pockets behind tight clusters of toys that the 30 cm rule seals off.

### Sample run in this repo

`docs/results/kitchen_seed1/` is a complete kitchen seed 1 run (Dec 25, PASS, 93.7% mapped,
closest 0.320 m to a loose object and 0.148 m to furniture, finished on its own at 104 s):
the saved map, the clearance logs, `overview.png`, the map with the driven path
(`map_path.png`), clearances and speed over time (`timeline.png`) and the run video `run.mp4`.

![kitchen seed 1](docs/results/kitchen_seed1/map_path.png)

## Quick start

### Native (Ubuntu 24.04, ROS 2 Jazzy)

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-slam-toolbox ros-jazzy-nav2-map-server \
     ros-jazzy-turtlebot3-description ros-jazzy-xacro ros-jazzy-rqt-graph \
     ros-jazzy-tf2-tools python3-scipy python3-matplotlib ffmpeg
mkdir -p ~/roomscout_ws/src && cd ~/roomscout_ws/src
git clone https://github.com/neptotech/roomscout.git roomscout_autonomy
cd ~/roomscout_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash

ros2 launch roomscout_autonomy roomscout.launch.py world:=kitchen seed:=1
```

That single command is the whole solution for one room: Gazebo and RViz open, the robot maps
the room, saves the map, writes an overview image and a video of the run into the run folder,
and closes everything. Nothing else has to be started.

| Argument | Default | Meaning |
|---|---|---|
| `world` | `bedroom` | `living_room`, `bedroom`, `kitchen`, `baby_room` |
| `seed` | `42` | picks the floor objects, their positions and rotations, and the start pose |
| `gui`, `rviz` | `true` | `gui:=false rviz:=false` runs headless |
| `time_limit` | `600` | sim seconds per room; the map is saved 60 s before this |
| `x`, `y`, `yaw` | from seed | optional fixed start pose (world frame) |
| `lidar_noise` | `0.01` | LiDAR range noise standard deviation (m) |
| `exit_when_done` | `true` | close everything once the map and report are saved (`false` keeps the windows open) |
| `report` | `true` | write `overview.png`, `rule_boundaries.png`, map/timeline PNGs and the run MP4 into the run folder |
| `output_dir` | `~/roomscout_maps` | maps, reports and clearance logs |
| `document` | `true` | save `tf_tree.pdf`, `node_graph.png`, `nodes.txt`, `topics.txt` in the run folder |
| `graph` | `false` | also open the live rqt_graph window |

For testing there is a batch helper. It runs the same launch for all four rooms of one seed,
one after another (headless unless `GUI=true`), then builds a report with a video per room:

```bash
./scripts/run_all_rooms.sh 42             # headless
GUI=true ./scripts/run_all_rooms.sh 42    # with Gazebo and RViz windows
```

### Docker (any Linux with Docker, nothing else needed)

```bash
git clone https://github.com/neptotech/roomscout.git roomscout && cd roomscout
docker build -t roomscout:jazzy .          # first build downloads ~3 GB (ROS + Gazebo)
./docker/run.sh                            # all four rooms, seed 42, then the combined report
./docker/run.sh 7                          # all four rooms, seed 7
./docker/run.sh world:=kitchen seed:=1     # a single room
```

`docker/run.sh` passes your X11 screen into the container, so Gazebo and RViz (with the saved
config) open on their own for every room. Results go to `runs/` inside the cloned repo (or
`$RUNS_DIR`), owned by you; nothing is written to your home folder. Each room gets its own
folder, and the all-rooms run adds `runs/report_seed<N>_<time>/` with the 4-room
`overview.png`, `rule_boundaries.png` and the videos.

## What happens in a run

1. The launch file generates the room for `world` and `seed` (`world_gen.py`) and writes the
   SDF and a ground-truth manifest to `/tmp/roomscout_worlds/`.
2. Gazebo starts, the robot is spawned and `ros_gz_bridge` connects `/scan`, `/cmd_vel`,
   `/odom`, `/tf`, `/clock` and `/joint_states`.
3. slam_toolbox builds `/map` and publishes `map → odom`.
4. The explorer picks places to look from, plans a route and drives on `/cmd_vel_raw`.
5. The safety node turns `/cmd_vel_raw` into `/cmd_vel`, slowing or stopping the robot before
   the chassis would get within 30 cm of a loose object or 10 cm of a wall.
6. The mission node tracks coverage. When the explorer reports there is nothing left to see
   (or coverage stops growing for 90 s, or time runs out) it saves the map through
   slam_toolbox, writes a report and publishes `/exploration_done`. The robot stops.
7. The clearance logger, the only node with ground truth, records the closest approach to
   every object. If a rule is ever broken it ends the run on the spot and marks it FAIL.
8. The overview image and the run video are rendered into the run folder (about a minute),
   then everything closes.

Each run writes `<output_dir>/<room>_seed<N>_<time>/` (`runs/` with Docker):

| File | Content |
|---|---|
| `map.pgm`, `map.yaml` | the map, saved by slam_toolbox |
| `posegraph.*` | serialized slam_toolbox pose graph |
| `map_raw.pgm`, `map_raw.yaml` | the same grid written by the mission node (fallback) |
| `mission_report.json` | why it stopped, sim time, coverage over time, explorer statistics |
| `clearance_summary.json` | closest distances, PASS/FAIL, collision, true coverage |
| `clearance.csv` | closest approach to every single object and when it happened |
| `clearance_trace.csv` | true pose, clearances, speed and commands every 0.1 s |
| `explorer_debug/` | explorer snapshots, used for the videos and for replaying decisions |
| `overview.png`, `<run>_map.png`, `<run>_timeline.png`, `<run>_path.csv`, `summary.csv` | post-run report (map with driven path, clearances and speed over time) |
| `<run>.mp4` | video of the run (see below) |
| `tf_tree.pdf`, `node_graph.png`, `nodes.txt`, `topics.txt` | TF tree (tf2_tools `view_frames`), node graph and the live node/topic lists |

## Nodes and topics

```mermaid
flowchart LR
  GZ[Gazebo Harmonic<br/>robot + room] -- /scan /odom /tf /clock --> BR[ros_gz_bridge]
  BR --> SLAM[slam_toolbox]
  SLAM -- /map, map→odom --> EX[explorer_node]
  BR -- /scan --> EX
  EX -- /cmd_vel_raw --> SAF[safety_node]
  BR -- /scan --> SAF
  SLAM -- /map --> SAF
  EX -- /explore/furniture_legs --> SAF
  SAF -- /cmd_vel --> BR
  SLAM -- /map --> MIS[mission_node]
  EX -- /explore/status --> MIS
  MIS -- save_map --> SLAM
  MIS -- /exploration_done --> EX & SAF & LOG
  GT[(/ground_truth/odom<br/>+ world manifest)] --> LOG[clearance_logger]
  LOG -- /clearance/collision<br/>/clearance/rule_break --> MIS
```

| Node | Subscribes | Publishes |
|---|---|---|
| `safety_node` | `/scan`, `/cmd_vel_raw`, `/map`, `/explore/furniture_legs`, `/exploration_done` | `/cmd_vel`, `/safety/markers` (30 cm and 10 cm zones), `/safety/state`, `/safety/min_margin` |
| `explorer_node` | `/map`, `/scan`, TF, `/exploration_done` | `/cmd_vel_raw`, `/explore/path`, `/explore/goal`, `/explore/markers`, `/explore/status`, `/explore/furniture_legs` |
| `mission_node` | `/map`, `/explore/status`, `/clearance/collision`, `/clearance/rule_break` | `/coverage`, `/mission/status`, `/exploration_done`; calls `/slam_toolbox/save_map` and `/slam_toolbox/serialize_map` |
| `clearance_logger` | `/ground_truth/odom`, world manifest, `/map`, `/cmd_vel_raw`, `/cmd_vel` | `/clearance/min_foreign`, `/clearance/min_fixed`, `/clearance/collision`, `/clearance/rule_break`, log files |

TF tree: `map → odom → base_footprint → base_link → lidar_link` (plus the wheel links).

RViz opens automatically with `config/roomscout.rviz`: robot model, raw `/scan`, the live
`/map`, TF frames, the 30 cm (red) and 10 cm (orange) zones around the chassis, the current goal
and path, the detected loose objects with their 30 cm rings (orange) and the recognised
furniture legs with their 10 cm rings (blue). A leg shows as a loose object until enough of its
table or stool has been seen to recognise it.

Node graph and TF tree: `docs/rqt_graph.png` (rqt_graph during a run), `docs/node_graph.png`
and `docs/tf_tree.pdf`. The last two are written automatically into every run folder about 30 s
after start (`graph_snapshot` reads the live ROS graph the same way rqt_graph does, without a
window), so the docs can always be refreshed from any run.

All the logic lives in `roomscout_autonomy/core/` as plain Python without ROS. The nodes are
thin wrappers around it, which is what makes the offline tests below possible.

## How it stays safe

**Toy or table leg?** A 2D LiDAR at 18 cm cannot tell a toy from a table leg, so the robot
decides by geometry (`core/perception.py`):

* The scan is split wherever neighbouring points jump apart. A segment that is small
  (under 0.42 m across) and stands in front of its background on both sides is a candidate
  loose object.
* If it sits on a large connected structure in the SLAM map (walls, beds, counters) it is
  treated as fixed. Otherwise door jambs would look like poles and block doorways.
* Furniture legs come in patterns, toys don't. Three thin isolated posts on the corners of a
  right angle, with free floor visible between them, are recognised as legs (a table-sized
  rectangle needs all four). Legs get the 10 cm rule, everything else that is small keeps 30 cm.
  A missed leg costs some coverage, never safety. In all test maps every visible chair and
  stool leg was found and no toy was ever taken for a leg.

**Three layers keep the limits:**

| Layer | How | Margin |
|---|---|---|
| Planner (`core/planner.py`) | the robot centre must stay clear of obstacle cells by its radius plus the rule; paths prefer open floor | +4.5 cm fixed, +5 cm loose objects |
| Safety filter (`core/safety_filter.py`) | the exact chassis rectangle is predicted 0.8 s ahead for every command; speed is scaled down until the predicted clearance stays above the limit; when already too close, only moves that increase clearance pass | stops at 12.5 cm / 32.5 cm |
| Stale command stop | no `/cmd_vel_raw` for 0.5 s means stop | |

Clearances are always measured from the chassis edge (x from −0.105 to 0.042 m, y ±0.092 m in
`base_footprint`), as the rules require, never from the centre. The 5 cm grid is only used to
decide where to go; the safety filter and the clearance checks use exact distances.

**Narrow gaps.** Some gaps are wide enough for the 18.4 cm body plus the limits but too narrow
to turn in. The robot stops about 35 cm before such a gap, faces it and checks it against five
fresh scans: it searches for the best straight line through the gap (angle and side offset) and
simulates the chassis along it against the safety filter's limits. It goes in only if that line
fits, and then drives exactly that line, re-checking with every scan. A gap that fails is
closed and planned around; a robot that gets wedged backs out along its own track.

## How it decides where to go

With a 360° LiDAR the robot maps much more than it drives over, so the explorer plans where to
look from rather than which frontier to drive to:

1. **Targets** are the unknown floor cells of the SLAM map, minus cells that just flickered,
   tiny specks, and cells the robot already looked at clearly from two places that still stay
   unknown (usually the inside of objects).
2. **Viewpoints** are cells where the robot may stand and turn. For each one, 540 simulated
   rays count the targets a scan from there would map (out to 3.5 m, where beams are still
   close enough to fill 5 cm cells).
3. **Set cover**: greedily take the viewpoint that maps the most remaining targets until no
   viewpoint adds 10 cells.
4. **Tour**: the chosen viewpoints (up to 10) are ordered by an exact shortest tour using real
   driving distances, so the room is swept in one pass.
5. **Replanning**: the plan is redone with every map update. Targets seen on the way drop out,
   and the current goal is kept as long as it is still worth at least 6 cells.
6. **Finishing**: when nothing reachable would map 10 more cells, the explorer re-checks one
   near-passable gap up close and a few spots it has not stood on, then reports `COMPLETE`.

## Robot model

Base: **TurtleBot3 Burger** by ROBOTIS, Apache-2.0
(<https://github.com/ROBOTIS-GIT/turtlebot3>), package `turtlebot3_description` for meshes,
dimensions and inertias. Our URDF is `urdf/roomscout_burger.urdf.xacro`.

Changes:

1. LiDAR frame renamed `base_scan` → `lidar_link`.
2. LiDAR: 360 samples, 10 Hz, range 0.12–8.0 m (the real LDS-01 does 3.5 m), Gaussian range
   noise σ = 0.01 m switched on.
3. Gazebo Harmonic system plugins (`DiffDrive`, `JointStatePublisher`) instead of the Gazebo
   Classic ones.
4. Rear caster modelled as a frictionless sphere.
5. No IMU and no camera.
6. Added an `OdometryPublisher` on `/ground_truth/odom`, used only by the clearance logger.

The LiDAR beam is 0.182 m above the floor, so every floor object is at least 0.25 m tall.

## Worlds

Generated by `roomscout_autonomy/world_gen.py` from `world` and `seed`:

| World | Size | Contents | Floor objects |
|---|---|---|---|
| `living_room` | 5 × 6 m + hallway | sofa, coffee table, TV unit, armchair, bookshelf, 0.9 m doorway | 4–6 |
| `bedroom` | 4 × 4.5 m | bed with a 0.70 m gap to the wall, wardrobe, study table and chair | 5–8 |
| `kitchen` | 4 × 5 m | counters on two sides, island, three stools with thin legs, 0.90 m aisle | 4–6 |
| `baby_room` | 4 × 4.5 m | crib, toy shelf, dresser, flat play mat | 10–15 |

The seed picks how many floor objects there are, which types (toy block, ball, boot, bottle,
book stack, teddy, toy truck, bucket), where they are, how they are rotated, and where the
robot starts. Objects keep at least 0.3 m from walls, furniture and each other. Tables and
chairs leave at least 0.43 m under the top (the robot is 0.19 m tall), everything else reaches
the floor. To generate one by hand:
`ros2 run roomscout_autonomy world_gen --world kitchen --seed 3 --out /tmp/w`.

## Videos and reports

Every run ends with its report and video in its own folder (made from the files the run saved,
after the mission is over; this is the only place apart from the clearance logger that reads
ground truth). `run_all_rooms.sh` also collects the four rooms into
`~/roomscout_maps/report_seed<N>_<time>/` with a combined `overview.png`.

* the MP4: the robot's own map as it grows, its plan (orange numbers are the viewing
  spots in visiting order), the true objects and walls with their 30 cm / 10 cm limits drawn
  over it, the true robot (black box), a live commentary of its decisions, and charts of speed
  and turn rate including when the safety filter slowed it down;
* `rule_boundaries.png`: for each room, where the robot could legally go and what it could have
  seen, against what it actually mapped.

To make a video for a single run: `python3 test/run_video.py ~/roomscout_maps/<run>`.

## Offline tests (no ROS needed)

* `python3 test/sim2d.py --world bedroom --seed 42 --png out.png` runs the core logic against
  a 2D ray-cast world with LiDAR noise and a slam_toolbox-like mapper.
* `python3 test/batch_sim.py --seeds 1 2 3 4 5 6 7 8 9 42` runs all rooms and seeds and flags
  any rule break.
* `python3 test/node_sim.py --world kitchen --seed 1` runs the four real ROS node classes on a
  stub rclpy layer inside the same 2D simulator.
* `pytest test/` runs the unit tests, including regression tests built from real Gazebo scans.

These check the logic and the node wiring. Physics, real slam_toolbox maps and Gazebo sensor
output are only exercised in Gazebo itself.

## Known limitations

* A loose object pushed right against a wall or a big piece of furniture merges with it in the
  scan and in the map, so it would only get the 10 cm rule. The world generator keeps objects
  at least 0.3 m away from walls and furniture for this reason.
* Part of a room fenced off by toys more tightly than the 30 cm rule allows is mapped from a
  distance or left unknown. That is intended.
* Gazebo's `gpu_lidar` needs OpenGL. In Docker without a GPU, rendering is software only and
  slower.

## Layout

```
config/        RViz, slam_toolbox and bridge configuration
docker/        container entrypoint and run script
launch/        roomscout.launch.py
roomscout_autonomy/
  *_node.py    the ROS nodes (thin wrappers)
  clearance_logger.py, world_gen.py
  core/        perception, planner, explorer, safety filter (no ROS)
scripts/       run_all_rooms.sh (batch test + report helper)
test/          unit tests, 2D simulator, report and video tools
urdf/          robot model
```
