#!/bin/bash
# Run RoomScout in Docker with Gazebo + RViz on your screen.
#   ./docker/run.sh                          # bedroom, seed 42
#   ./docker/run.sh world:=kitchen seed:=7   # any launch arguments
#   HEADLESS=1 ./docker/run.sh world:=baby_room seed:=3   # no windows
# With no screen ($DISPLAY empty) it runs headless by itself.
# Maps and logs land in ~/roomscout_maps on the host.
set -e
IMAGE=${IMAGE:-roomscout:jazzy}
mkdir -p "$HOME/roomscout_maps"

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

docker run --rm -it --net=host --ipc=host \
  "${EXTRA[@]}" \
  -v "$HOME/roomscout_maps:/root/roomscout_maps" \
  "$IMAGE" \
  ros2 launch roomscout_autonomy roomscout.launch.py "${ARGS[@]}"
