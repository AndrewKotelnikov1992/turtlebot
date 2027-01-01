"""Offline replay of both ROS simulator log formats, with no MuJoCo dependency."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from robot_bringup.floor import Floor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from replay import physical_frames, render, samples


@pytest.fixture
def snapshot(tmp_path):
    grid = np.zeros((100, 100), np.int8)
    grid[[0, -1]] = grid[:, [0, -1]] = 100
    Floor(grid, .04, [-2., -2.], []).save(tmp_path)
    return tmp_path / "home.yaml"


def test_physical_replay_rotates_wheel_pose_and_handles_live_log(tmp_path, snapshot):
    leg = dict(kind="leg", x=.6, y=.3, width=.04)
    scenario = dict(start=[.3, .12, math.pi / 2], obstacles=[leg], grip=.8)
    first = dict(metres=0., contacts=0, coverage=.22, pose=scenario["start"],
                 wheel_pose=[0., 0., 0.], in_contact=False, contact_kind=None,
                 resumed=False, elapsed=4.95, mode="explore", result="running",
                 event="</script><script>alert(1)</script>", saved=False)
    last = dict(first, wheel_pose=[1., .25, -.25], pose=[.3, .27, 1.6],
                elapsed=6.75, contacts=1, in_contact=True, contact_kind="leg",
                result="collision")
    log = tmp_path / "live.jsonl"
    log.write_bytes(b"12M\t.\n" + json.dumps(dict(first, scenario=scenario)).encode()
                    + b"\n" + json.dumps(last).encode() + b'\n{"event":"\xd0')
    frames, obstacles = physical_frames(list(samples(log)))
    assert obstacles == [leg]
    assert [f["t"] for f in frames] == [4.95, 6.75]
    assert frames[0]["q"] == scenario["start"]
    assert frames[1]["q"] == pytest.approx([.05, 1.12, math.pi / 2 - .25])
    assert frames[1]["p"] == last["pose"]
    assert frames[1]["hit"] and frames[1]["result"] == "collision"
    output = tmp_path / "replay.html"
    render(snapshot, log, output)
    html = output.read_text()
    assert "Энкодеры" in html and '"kind":"leg"' in html
    assert "<script>alert(1)" not in html and r"\u003c/script>" in html


def test_legacy_replay_stays_planar(tmp_path, snapshot):
    log, output = tmp_path / "flat.jsonl", tmp_path / "flat.html"
    log.write_text(json.dumps(dict(metres=.1, contacts=0, coverage=.5,
                                  pose=[.2, 0., 0.], event="ok", saved=False)))
    render(snapshot, log, output)
    html = output.read_text()
    assert "Симуляция ROS 2" in html
    assert "Энкодеры" not in html


def test_zone_follows_initial_axle_rotation():
    from replay import initial_zones

    scenario = dict(start=[2., 1., math.pi / 2])
    assert not initial_zones(scenario)
    scenario["items"] = [dict(kind="zone", points=[[.5, 0.], [1., 0.], [1., -.25]])]
    np.testing.assert_allclose(initial_zones(scenario), [[[2., 1.5], [2., 2.], [2.25, 2.]]])
