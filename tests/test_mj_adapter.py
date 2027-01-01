"""ROS-free contracts for the optional MuJoCo sensor bridge."""

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from robot_bringup.floor import Floor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_adapter import PhysicalApartment, outcome


@pytest.fixture
def snapshot(tmp_path):
    pytest.importorskip("mujoco")
    grid = np.zeros((100, 100), np.int8)
    grid[[0, -1]] = grid[:, [0, -1]] = 100
    Floor(grid, .04, [-2., -2.], []).save(tmp_path)
    return tmp_path / "home.yaml"


def test_bridge_uses_encoders_in_local_coordinates_and_reports_effective_scene(snapshot):
    patch = dict(kind="slippery", x=.5, y=0., width=.5, depth=.8)
    scenario = dict(start=[0., 0., 0.], obstacles=[patch], grip=.9)
    start = [.5, 0., math.pi / 2]
    robot = PhysicalApartment(snapshot, scenario, start)
    assert robot.wheel_pose == (0., 0., 0.)
    for _ in range(20):
        robot.advance(.18, 0.)
    frame = json.loads(json.dumps(robot.metrics(), allow_nan=False))
    assert frame["scenario"] == dict(scenario, start=start)
    assert frame["wheel_pose"][0] > .16 and abs(frame["wheel_pose"][1]) < .005
    assert frame["pose"][0] == pytest.approx(.5, abs=.01)
    assert 0 < frame["pose"][1] < .08
    assert frame["metres"] < .08
    assert frame["elapsed"] == 1.


def test_observation_stops_at_obstacles_and_excludes_missing_rays(snapshot):
    mirror = dict(kind="mirror", x=.5, y=0., width=.02, depth=2., dropout=1.)
    scenario = dict(start=[0., 0., 0.], obstacles=[mirror])
    robot = PhysicalApartment(snapshot, scenario)
    scan = robot.scan()
    assert np.isinf(scan[227]) and np.isfinite(scan[0])
    assert 0 < robot.metrics()["coverage"] < 1
    assert not robot.map.seen[50, 56]  # lost ray in front of the mirror
    assert not robot.map.seen[50, 75]  # behind the mirror
    robot = PhysicalApartment(snapshot, dict(scenario, obstacles=[dict(mirror, dropout=0.)]))
    robot.scan()
    assert robot.map.seen[50, 56]
    assert not robot.map.seen[50, 75]
    robot = PhysicalApartment(snapshot, dict(scenario, obstacles=[
        dict(mirror, dropout=0., reflect=1.)
    ]))
    assert robot.scan()[227] > 1.
    assert not robot.map.seen[50, 75]  # reflected return must not count as floor


def test_backing_away_does_not_count_as_resumed_forward_travel(snapshot):
    bar = dict(kind="bar", x=.30, y=0., width=.04, depth=.4)
    robot = PhysicalApartment(snapshot, dict(start=[0., 0., 0.], obstacles=[bar]))
    for _ in range(50):
        robot.advance(.18, 0.)
    assert robot.metrics()["in_contact"]
    for _ in range(40):
        robot.advance(-.12, 0.)
    frame = robot.metrics()
    assert frame["contacts"] == 1 and frame["contact_kind"] == "bar"
    assert not frame["in_contact"] and not frame["resumed"]
    for _ in range(22):
        robot.advance(.18, 0.)
    assert robot.metrics()["resumed"]


def test_physics_check_cannot_succeed_on_timeout_stale_data_or_failed_continuation():
    m = dict(stamp=time.monotonic(), contacts=1, contact_kind="bar", metres=2.,
             coverage=.97, in_contact=False, resumed=True)
    done = dict(mode="idle", saved=True)
    assert outcome(m, done, False) == "complete"
    assert outcome(m, dict(done, mode="explore"), False) == "running"
    assert outcome(m, done, True) == "timeout"
    assert outcome(m, dict(done, saved=False), False) == "paused"
    assert outcome(dict(m, contacts=2), done, False) == "collision"
    assert outcome(dict(m, contact_kind="mirror"), done, False) == "collision"
    assert outcome(dict(m, resumed=False), done, False) == "no_continuation"
    assert outcome(dict(m, in_contact=True), done, False) == "no_continuation"
    assert outcome(dict(m, coverage=.92), done, False) == "incomplete"
    assert outcome(dict(m, metres=.1), done, False) == "no_progress"
    with pytest.raises(RuntimeError, match="stopped updating"):
        outcome(dict(m, stamp=time.monotonic() - 3.), done, False)
