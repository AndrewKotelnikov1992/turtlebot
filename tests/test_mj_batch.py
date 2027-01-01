"""Sensor-driven recovery probes. No ROS, sockets or hardware."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from robot_bringup.floor import Floor

pytest.importorskip("mujoco")
SIM = Path(__file__).resolve().parents[1] / "simulation"
sys.path.insert(0, str(SIM))
from mj_batch import run, scenario


@pytest.fixture
def floor():
    return Floor(np.zeros((110, 110), np.int8), .04, [-2., -2.], [])


def probe(floor, kind):
    scene = scenario((0., 0., 0.), kind, np.random.default_rng(42))
    return run(floor, scene)


def test_control_advances_without_recovery(floor):
    result = probe(floor, "clear")
    assert result["outcome"] == "clear" and not result["contacts"]
    assert .49 < result["approach_m"] < .52
    assert result["retreat_m"] == 0


@pytest.mark.parametrize("kind", ["leg", "mirror"])
def test_visible_obstacles_are_avoided_without_contact(floor, kind):
    result = probe(floor, kind)
    assert result["cause"] == "guard" and not result["contacts"]
    assert (result["mirror_rays"] > 0) == (kind == "mirror")
    assert result["reverse_confirmed"] and result["retreat_m"] == .10
    assert result["outcome"] == "resumed"


def test_hidden_bar_requires_independently_confirmed_release(floor):
    result = probe(floor, "bar")
    assert result["contacts"] == 1 and result["last_contact"] == "bar"
    assert result["cause"] in {"stall", "slip"} and result["reverse_confirmed"]
    assert result["retreat_m"] >= .22 and result["outcome"] == "resumed"
    assert result["metres"] >= result["approach_m"] + result["retreat_m"] + .15


def test_unloaded_wheels_cannot_count_as_success(floor):
    result = probe(floor, "carpet")
    assert result["last_contact"] == "carpet" and result["cause"] == "slip"
    assert result["wheel_m"] > result["metres"] + .1
    assert result["outcome"] in {"reverse_failed", "reverse_stall", "unconfirmed"}
    assert not result["reverse_confirmed"] and result["seconds"] < 10.


def test_partition_independent_starts_and_jsonl_export(tmp_path, floor):
    floor.save(tmp_path)
    command = [sys.executable, str(SIM / "mj_batch.py"), str(tmp_path / "home.yaml"),
               "--seed", "1204", "--kinds", "clear", "leg"]
    both = subprocess.run(command + ["--workers", "2", "--count", "2"],
                          capture_output=True, check=True, text=True)
    again = subprocess.check_output(command + ["--first", "1", "--count", "1"], text=True)
    assert both.stdout.splitlines()[1] == again.strip()
    row = json.loads(again)
    assert row["kind"] == "leg" and row["id"] == 1 and row["seed"] == 1204
    assert run(floor, row["scenario"])["outcome"] == row["outcome"]
    assert json.loads(both.stderr)["leg"][row["outcome"]] == 1


def test_mirror_without_direct_returns_does_not_get_an_invisible_stop_sensor(floor):
    result = probe(floor, "blind_mirror")
    assert result["mirror_rays"] > 0 and result["last_contact"] == "mirror"
    assert result["outcome"] == "collision"  # backing away cannot undo the collision
