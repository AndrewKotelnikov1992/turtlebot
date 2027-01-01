#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
workspace="$PWD/ros2_ws"
if [[ ! -f "$workspace/install/setup.bash" ]]; then workspace="$PWD/src/ecu/ros2_ws"; fi
test -f "$workspace/install/setup.bash"
docker run --rm --network none --ipc=private -e TB_DATA=/tmp -e ROS_DOMAIN_ID=98 -e ROS_LOCALHOST_ONLY=1 \
    -e OPENBLAS_NUM_THREADS=1 -v "$workspace:/ros2_ws:ro" -v "$PWD/simulation:/sim:ro" \
    tx2-ros2-humble:home-v1 bash -c 'source /ros2_ws/install/setup.bash && python3 /sim/uart.py'
