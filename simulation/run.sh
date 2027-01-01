#!/bin/bash
set -e
# Run only in a container without hardware or host networking.
test ! -e /dev/ttyTHS2
test "$ROS_DOMAIN_ID" = 97
test "$ROS_LOCALHOST_ONLY" = 1
test "$TB_SIMULATION" = 1
test "$TB_DATA" = /tmp/mission
source /opt/ros/humble/setup.bash
if [[ "${TB_TEST_CASE:-}" == mujoco && ! -f /ros2_ws/install/setup.bash ]]; then
    # A clean checkout has no colcon overlay. Keep even setuptools' temporary
    # files off the read-only source tree. The launch file looks up lidar
    # resources by package name but never starts a hardware node in simulation.
    overlay=$(mktemp -d)
    mkdir "$overlay/src"
    cp -R /ros2_ws/src/robot_bringup /ros2_ws/src/ldrobot-lidar-ros2/ldlidar_node "$overlay/src/"
    (cd "$overlay" && colcon build --cmake-args -DBUILD_TESTING=OFF)
    source "$overlay/install/setup.bash"
else
    source /ros2_ws/install/setup.bash
fi
mkdir -p "$TB_DATA"
if [[ "${TB_TEST_CASE:-}" == apartment ]]; then
    gcc -O2 -shared -fPIC /sim/rays.c -lm -o /tmp/rays.so
    export TB_RAYS=/tmp/rays.so
fi
room_path="/ros2_ws/src/robot_bringup:${PYTHONPATH:-}"
if [[ "${TB_TEST_CASE:-}" == mujoco && -n "${TB_MJ_DEPS:-}" ]]; then
    # Only physics imports the optional wheels. Keep ROS on its packaged NumPy.
    room_path="$TB_MJ_DEPS:$room_path"
fi
PYTHONPATH="$room_path" python3 /sim/room.py &
room=$!
trap 'kill "$room" 2>/dev/null || true' EXIT
if [[ "${TB_TEST_CASE:-}" == mujoco ]]; then
    # An exception in physics must terminate the test, not leave a live ROS
    # stack with silently stale sensor messages.
    ros2 launch robot_bringup robot_bringup.launch.py &
    stack=$!
    trap 'kill "$room" "$stack" 2>/dev/null || true' EXIT
    wait -n "$room" "$stack"
    exit 1
fi
ros2 launch robot_bringup robot_bringup.launch.py
