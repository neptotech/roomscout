#!/bin/bash
# Run RoomScout in Docker with Gazebo + RViz on your screen.
#   ./docker/run.sh                          # bedroom, seed 42
#   ./docker/run.sh world:=kitchen seed:=7   # any launch arguments
#   HEADLESS=1 ./docker/run.sh world:=baby_room seed:=3   # no windows
# With no screen ($DISPLAY empty) it runs headless by itself.
# Maps, reports and videos land in runs/ next to this repo's files
# (set RUNS_DIR to put them somewhere else).
set -e
IMAGE=${IMAGE:-roomscout:jazzy}
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RUNS_DIR=${RUNS_DIR:-$REPO/runs}
mkdir -p "$RUNS_DIR"
RUNS_DIR="$(cd "$RUNS_DIR" && pwd)"

EXTRA=()
if [ -z "$DISPLAY" ]; then HEADLESS=1; fi
if [ -z "$HEADLESS" ]; then
  xhost +local:docker >/dev/null 2>&1 || true
  EXTRA+=(-e DISPLAY="$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix:rw -e QT_X11_NO_MITSHM=1)
  ARGS=("$@")
else
  ARGS=(gui:=false rviz:=false "$@")
fi
# GPU rendering if available (Intel/AMD via /dev/dri), else software
if [ -d /dev/dri ]; then EXTRA+=(--device /dev/dri); fi

# the container runs as root; hand the results back to you when it ends
docker run --rm -it --net=host --ipc=host \
  "${EXTRA[@]}" \
  -v "$RUNS_DIR:/root/roomscout_maps" \
  "$IMAGE" \
  bash -c 'ros2 launch roomscout_autonomy roomscout.launch.py "$@"; rc=$?;
           chown -R '"$(id -u):$(id -g)"' /root/roomscout_maps; exit $rc' _ "${ARGS[@]}"
echo "results: $RUNS_DIR"
