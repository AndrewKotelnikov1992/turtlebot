"""Reproduce an under-desk exit without requiring a private apartment map."""
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SIM = Path(__file__).resolve().parents[1] / "simulation"
sys.path.insert(0, str(SIM))
from mj_desk import desk_scenario


def test_desk_cli_rotates_positions_and_headings_about_axle():
    cmd = [sys.executable, str(SIM / "mj_desk.py"), "--start", "2", "-1",
           str(math.pi/2), "--chair", "tip", "--rug-gap", ".03", "--chair-gap", ".08"]
    result = subprocess.check_output(cmd)
    assert result == subprocess.check_output(cmd)
    scene = json.loads(result)
    assert scene["start"] == [2., -1., math.pi/2]
    original = desk_scenario((0., 0., 0.), chair="tip", rug_gap=.03, chair_gap=.08)
    rug, tip = original["obstacles"][:2]
    assert rug["y"] + rug["depth"]/2 == pytest.approx(-.155)
    assert tip["y"] - tip["depth"]/2 == pytest.approx(.205)
    assert rug["height"] == .01
    for local, world in zip(original["obstacles"], scene["obstacles"], strict=True):
        assert world == dict(local, x=pytest.approx(2 - local["y"]),
                             y=pytest.approx(-1 + local["x"]),
                             yaw=pytest.approx(math.pi/2 + local["yaw"]))


@pytest.mark.parametrize("options", [dict(chair="unknown"), dict(chair_gap=-.05),
                                     dict(rug_gap=math.inf), dict(start=(0, 0, math.nan))])
def test_invalid_layout(options):
    with pytest.raises(ValueError):
        desk_scenario(**{"start": (0., 0., 0.), **options})


@pytest.mark.parametrize("chair", ["leg", "tip"])
def test_visible_dock_clear_departure_and_side_contact(chair):
    pytest.importorskip("mujoco")
    from mj_scene import Physics
    from robot_bringup.floor import Floor
    from robot_bringup.motion import blocked, dock, project

    scene = desk_scenario((.2, -.25, .93), chair=chair)
    floor = Floor(np.zeros((100, 100), np.int8), .04, [-2., -2.], [])
    world = Physics(floor, scene["obstacles"])
    world.reset(scene["start"])
    points = project(world.scan(), -math.pi, math.tau/454)
    assert dock(points) == {"range_m": .216, "offset_m": 0.}
    assert not blocked(points, .15, 0.)
    # Only the tall tube intersects the horizontal beam.
    distance = np.linalg.norm(points - [.30, .199], axis=1).min()
    assert (distance < .02) == (chair == "leg")
    world.advance(.15, 0., 3.)
    assert math.dist(world.pose[:2], scene["start"][:2]) > .42
    assert world.contacts == 0
    # The left rear corner can strike either obstacle in a right pivot.
    world.advance(0., -.55, 1.3)
    assert world.last_contact_kind == ("leg" if chair == "leg" else "bar")
    # Turning left too soon sweeps the right corner onto the rug.
    world.reset(scene["start"])
    world.advance(.15, 0., 1.35)
    world.advance(.06, .5, 3.)
    assert world.last_contact_kind == "carpet"


def test_straight_exit_only_while_passing_a_visible_side_support():
    pytest.importorskip("mujoco")
    from mj_scene import Physics
    from robot_bringup.floor import Floor
    from robot_bringup.motion import passing_dock_support, project

    scene = desk_scenario([0., 0., 0.])
    floor = Floor(np.zeros((110, 110), np.int8), .04, [-2., -2.], [])
    world = Physics(floor, scene["obstacles"])
    world.reset(scene["start"])
    world.advance(.15, 0., 1.45)
    pose = world.pose
    points = project(world.scan(), -math.pi, math.tau/454)
    assert passing_dock_support(pose[0], points, floor, pose)
    assert not passing_dock_support(.58, points, floor, pose)
    assert not passing_dock_support(.2, points[:30], floor, pose)
    assert not passing_dock_support(.2, np.vstack((points, [.25, .02])), floor, pose)
    forbidden = dict(kind="zone", points=[[.35,-.3], [.35,.3], [.45,.3], [.45,-.3]])
    blocked = Floor(floor.raw, floor.r, floor.origin, [forbidden])
    assert not passing_dock_support(.2, points, blocked, pose)
    # Once behind both corners the leg must no longer extend the exit.
    for _ in range(90):
        points = project(world.scan(), -math.pi, math.tau/454)
        if not passing_dock_support(world.pose[0], points, floor, world.pose):
            break
        world.advance(.11, 0.)
    assert .55 < world.pose[0] <= .59 and not world.contacts


def test_marked_carpet_is_opt_in_and_in_the_fresh_map_frame():
    start = [2., 1., math.pi / 2]
    base = desk_scenario(start, rug_gap=.35)
    marked = desk_scenario(start, rug_gap=.35, mark_rug=True)
    assert "items" not in base
    assert marked["obstacles"] == base["obstacles"]
    zone, = marked["items"]
    assert zone["kind"] == "zone"
    assert zone["points"][0] == pytest.approx((-.23, -.475))
    assert zone["points"][2] == pytest.approx((.87, -1.075))
