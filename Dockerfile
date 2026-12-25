# RoomScout: ROS 2 Jazzy + Gazebo Harmonic + slam_toolbox.
#   docker build -t roomscout:jazzy .
#   ./docker/run.sh world:=bedroom seed:=42
FROM osrf/ros:jazzy-desktop

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-ros-gz \
        ros-jazzy-slam-toolbox \
        ros-jazzy-nav2-map-server \
        ros-jazzy-turtlebot3-description \
        ros-jazzy-xacro \
        ros-jazzy-robot-state-publisher \
        ros-jazzy-rqt-graph \
        ros-jazzy-tf2-tools \
        python3-numpy \
        python3-scipy \
        python3-matplotlib \
        ffmpeg \
        python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
COPY . /ws/src/roomscout_autonomy
RUN . /opt/ros/jazzy/setup.sh && colcon build && rm -rf build log

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "roomscout_autonomy", "roomscout.launch.py"]
