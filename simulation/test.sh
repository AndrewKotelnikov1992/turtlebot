#!/bin/bash
# Run from a release or a source checkout. Never share IPC, devices or networking.
set -euo pipefail
cd "$(dirname "$0")/.."
workspace="$PWD/ros2_ws"
if [[ ! -d "$workspace/src" ]]; then workspace="$PWD/src/ecu/ros2_ws"; fi
if [[ "${1:-}" == mujoco && ! -f "$workspace/install/setup.bash" ]]; then
    test -f "$workspace/src/robot_bringup/setup.py"
    test -f "$workspace/src/ldrobot-lidar-ros2/ldlidar_node/CMakeLists.txt" || {
        echo 'Missing ldlidar_node. Initialize the lidar submodule before running MuJoCo.' >&2
        exit 1
    }
else
    test -f "$workspace/install/setup.bash"
fi
extra=()
image=tx2-ros2-humble:home-v1
if [[ "${1:-}" == apartment || "${1:-}" == mujoco ]]; then
    test -f "$2/home.yaml"
    extra=(-v "$(realpath "$2"):/world:ro" -e TB_START="${TB_START:-null}")
fi
if [[ "${1:-}" == mujoco ]]; then
    test -f "${3:?Supply a MuJoCo scenario JSON file as argument 3}"
    extra+=(--pull=never -e MUJOCO_GL=disable -v "$(realpath "$3"):/scene.json:ro")
    if [[ -n "${TB_MJ_DEPS:-}" ]]; then
        test -f "$TB_MJ_DEPS/mujoco/__init__.py" || {
            echo 'TB_MJ_DEPS must contain MuJoCo installed for the container architecture and Python version.' >&2
            exit 1
        }
        extra+=(-v "$(realpath "$TB_MJ_DEPS"):/deps:ro" -e TB_MJ_DEPS=/deps)
    else
        image=tx2-ros2-humble:mujoco
    fi
    image="${TB_MJ_IMAGE:-$image}"
fi
sim=$(docker run -d --network none --ipc=private --shm-size=96m \
    -e TB_TEST_CASE="${1:-}" -e ROS_DOMAIN_ID=97 -e ROS_LOCALHOST_ONLY=1 -e TB_SIMULATION=1 \
    -e TB_DATA=/tmp/mission -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -v "$workspace:/ros2_ws:ro" -v "$PWD/simulation:/sim:ro" \
    "${extra[@]}" "$image" bash /sim/run.sh)
trap 'docker rm -f "$sim" >/dev/null' EXIT
trap 'docker logs --tail 100 "$sim" >&2' ERR
if [[ "${1:-}" == apartment || "${1:-}" == mujoco ]]; then
    docker exec -e TB_DURATION="${TB_DURATION:-480}" "$sim" python3 /sim/check.py
    exit
fi
if [[ "${1:-}" == go || "${1:-}" == uturn ]]; then
    docker exec -e TB_TEST_GO=1 "$sim" python3 /sim/check.py
    exit
fi
if [[ "${1:-}" == slip ]]; then
    docker exec "$sim" python3 /sim/check.py
    exit
fi
if [[ "${1:-}" == recovery ]]; then
    docker exec -e TB_TEST_RECOVERY=1 "$sim" bash -c 'source /opt/ros/humble/setup.bash; python3 /sim/check.py'
    exit
fi
docker exec "$sim" python3 /sim/check.py
docker restart -t 2 "$sim" >/dev/null
docker exec "$sim" python3 /sim/check.py
