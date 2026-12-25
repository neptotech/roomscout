#!/bin/bash
# Run RoomScout in Docker with Gazebo + RViz on your screen.
#   ./docker/run.sh                          # all four rooms, seed 42, + combined report
#   ./docker/run.sh 7                        # all four rooms, seed 7
#   ./docker/run.sh world:=kitchen seed:=1   # one room (any launch arguments)
# Maps, reports and videos land in runs/ inside this repo (or $RUNS_DIR).
set -e
IMAGE=${IMAGE:-roomscout:jazzy}
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RUNS_DIR=${RUNS_DIR:-$REPO/runs}
mkdir -p "$RUNS_DIR"
RUNS_DIR="$(cd "$RUNS_DIR" && pwd)"

if [ $# -eq 0 ] || [[ "$1" =~ ^[0-9]+$ ]]; then
  CMD="/ws/src/roomscout_autonomy/scripts/run_all_rooms.sh ${1:-42}"
  set --
else
  CMD='ros2 launch roomscout_autonomy roomscout.launch.py "$@"'
fi

xhost +local:docker >/dev/null 2>&1 || true
EXTRA=(-e DISPLAY="$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix:rw -e QT_X11_NO_MITSHM=1
       -e GUI=true)
# GPU rendering if available (Intel/AMD via /dev/dri), else software
if [ -d /dev/dri ]; then EXTRA+=(--device /dev/dri); fi

# the container runs as root; hand the results back to you when it ends
docker run --rm -it --net=host --ipc=host \
  "${EXTRA[@]}" \
  -v "$RUNS_DIR:/root/roomscout_maps" \
  "$IMAGE" \
  bash -c "$CMD"'; rc=$?;
           chown -R '"$(id -u):$(id -g)"' /root/roomscout_maps; exit $rc' _ "$@"
echo "results: $RUNS_DIR"
