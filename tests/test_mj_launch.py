"""Verify Docker and ROS test boundaries without a daemon, ROS or robot."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

SIM = Path(__file__).resolve().parents[1] / "simulation"
sys.path.insert(0, str(SIM))


@pytest.mark.parametrize("deps,image,expected", [
    (True, "", "tx2-ros2-humble:home-v1"),
    (False, "", "tx2-ros2-humble:mujoco"),
    (True, "custom:humble", "custom:humble"),
])
def test_mujoco_mounts_only_read_only_inputs(tmp_path, deps, image, expected):
    sim = tmp_path / "simulation"
    sim.mkdir()
    shutil.copy(SIM / "test.sh", sim)
    workspace = tmp_path / "src/ecu/ros2_ws"
    for path in (workspace / "src/robot_bringup/setup.py",
                 workspace / "src/ldrobot-lidar-ros2/ldlidar_node/CMakeLists.txt",
                 tmp_path / "arm 64/mujoco/__init__.py",
                 tmp_path / "scene.json", tmp_path / "world/home.yaml"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/bash\nif [[ "$1" == run ]]; then printf "%s\\n" "$@" > args; echo mock; fi\n')
    docker.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", TB_MJ_IMAGE=image,
               TB_MJ_DEPS=str(tmp_path / "arm 64") if deps else "")
    subprocess.run(["bash", "simulation/test.sh", "mujoco", "world", "scene.json"],
                   check=True, env=env, cwd=tmp_path)
    args = (tmp_path / "args").read_text().splitlines()
    assert args[-3:] == [expected, "bash", "/sim/run.sh"]
    assert args[args.index("--network") + 1] == "none"
    assert {"--ipc=private", "--pull=never", "ROS_DOMAIN_ID=97", "MUJOCO_GL=disable"} <= set(args)
    assert not {"--device", "--privileged"}.intersection(args)
    mounts = [args[i+1] for i, arg in enumerate(args) if arg == "-v"]
    assert all(v.endswith(":ro") and not v.startswith("/dev") for v in mounts)
    assert (f"{tmp_path}/arm 64:/deps:ro" in mounts) is deps
    assert ("TB_MJ_DEPS=/deps" in args) is deps


@pytest.mark.parametrize("duration,coverage,fault,result", [
    ("10", .95, None, "complete"),
    ("10", .94, None, "incomplete"),
    ("10", .99, "no scan", "paused"),
    ("1e-12", .99, None, "timeout"),
    ("10", float("nan"), None, "invalid"),
])
def test_idle_saved_does_not_override_physics_failure(monkeypatch, capsys, duration, coverage,
                                                     fault, result):
    for name, value in dict(TB_SIMULATION="1", TB_DATA="/tmp/mission", ROS_DOMAIN_ID="97",
                            TB_TEST_CASE="mujoco", TB_DURATION=duration).items():
        monkeypatch.setenv(name, value)
    metrics = dict(coverage=coverage, contacts=0, metres=1., stamp=time.monotonic())
    state = dict(mode="idle", saved=True, goal=None, fault=fault, cmd=[0, 0],
                 odom=[0, 0, 0], events=[dict(text="done")])
    replies = [dict(mapping=True, saved=False, fault=None), {}, state, {}, state]
    with patch("socket.socket") as sock, patch.object(Path, "read_text", return_value=json.dumps(metrics)):
        sock.return_value.__enter__.return_value.recv.side_effect = [
            json.dumps(s).encode() for s in replies
        ]
        if result == "invalid":
            with pytest.raises(RuntimeError, match="Invalid MuJoCo measurements"):
                runpy.run_path(str(SIM / "check.py"))
            return
        if result == "complete":
            with pytest.raises(SystemExit) as exc:
                runpy.run_path(str(SIM / "check.py"))
            assert exc.value.code == 0
        else:
            with pytest.raises(AssertionError, match=result):
                runpy.run_path(str(SIM / "check.py"))
        record = json.loads(capsys.readouterr().out)
        assert record["result"] == result
        assert record["timed_out"] is (result == "timeout")
