import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml

from robot_bringup.floor import Floor, Exploration
from robot_bringup.lattice import primitives
from robot_bringup.motion import ClearanceStep, SurveyTurn, blocked, ZERO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from apartment import Apartment


def room(tmp_path):
    grid = np.zeros((100, 120), np.int8)
    grid[[0,-1]] = grid[:, [0,-1]] = 100
    grid[20:80, 68] = 100
    Floor(grid, .04, [-2., -2.], []).save(tmp_path)
    return Apartment(tmp_path / "home.yaml", (0., 0., 0.))


def test_grid_clipping_and_wheels(tmp_path):
    w = room(tmp_path)
    assert w.scan()[227] == pytest.approx(.7531, abs=.02)
    assert not w.seen[50, 80]
    assert w.collision((.7, 0., 0.))
    assert not w.collision((.6, 0., 0.))
    assert w.collision((.6, 0., math.pi))
    assert w.collision((-1.9, 0., 0.))
    w.advance(0., 1., .4)
    assert w.pose == pytest.approx((0., 0., .4))
    assert w.wheels[0] == -w.wheels[1]
    w.advance(.4, 0., 3.)
    assert w.contacts == 1
    assert not w.collision(w.pose)
    assert w.pose[0] < .72


@pytest.mark.skipif(not shutil.which("gcc"), reason="no C compiler")
def test_raycast_equivalence(tmp_path, monkeypatch):
    lib = tmp_path / "rays.so"
    src = Path(__file__).resolve().parents[1] / "simulation/rays.c"
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", src, "-lm", "-o", lib], check=True)
    monkeypatch.delenv("TB_RAYS", raising=False)
    reference = room(tmp_path)
    monkeypatch.setenv("TB_RAYS", str(lib))
    fast = room(tmp_path)
    for yaw in [.016, .85, -2.5]:
        fast.pose = reference.pose = (.13, .07, yaw)
        np.testing.assert_allclose(fast.scan(), reference.scan())
        np.testing.assert_array_equal(fast.seen, reference.seen)


def test_lattice_geometry():
    params = yaml.safe_load((Path(__file__).parents[1] /
        "src/ecu/ros2_ws/src/robot_bringup/config/nav.yaml").read_text())
    local, glob = [params[k][k]["ros__parameters"] for k in ("local_costmap", "global_costmap")]
    assert local["footprint"] == glob["footprint"]
    assert local["footprint_padding"] == glob["footprint_padding"]
    data = primitives()
    meta = data["lattice_metadata"]
    assert meta["grid_resolution"] == local["resolution"] == glob["resolution"]
    angles = meta["heading_angles"]
    assert len(angles) == 16
    for i, a in enumerate(angles):
        group = [p for p in data["primitives"] if p["start_angle_index"] == i]
        assert len(group) == 5
        assert sum(p["trajectory_length"] == 0 for p in group) == 2
        for p in group:
            x, y, b = p["poses"][-1]
            assert x/.04 == pytest.approx(round(x/.04), abs=1e-6)
            assert y/.04 == pytest.approx(round(y/.04), abs=1e-6)
            assert b == angles[p["end_angle_index"]]
            assert all(0 <= q[2] < math.tau for q in p["poses"])
            assert p["trajectory_length"] >= math.hypot(x, y) - 1e-7
            assert x*math.cos(a)+y*math.sin(a) >= 0.


def tight():
    # Reported rear/right return in the kitchen. Use a complete frontal scan.
    a = np.linspace(-math.pi, math.pi, 455)
    points = np.column_stack((2*np.cos(a), 2*np.sin(a)))
    return np.vstack((points, [-.269, -.155], [.215, -.158]))


def test_clearance_step_validates_actual_progress_and_rechecks(tmp_path):
    f = room(tmp_path).floor
    p = (0., 0., 0.)
    pts = tight()
    assert all(blocked(pts, 0., w) for w in (-1.32, 1.32))
    step = ClearanceStep.choose(1., p, f, p, pts, -1)
    assert step.distance == .03
    assert step.command(1.1, p, f, p, pts) == (.06, 0.)
    assert step.command(1.6, (.03, 0., 0.), f, p, pts) == ZERO
    assert SurveyTurn.choose(1.7, p, pts-[.03, 0.])
    for bad in [np.vstack((pts, [.16, .01])), pts[pts[:,0]<0], pts[:20]]:
        assert ClearanceStep.choose(1., p, f, p, bad, -1) is None
        with pytest.raises(ValueError):
            step.command(1.1, p, f, p, bad)
    for now, odom in [(4., p), (1.2, (.01, .02, 0.)), (1.2, (.01, 0., .12))]:
        with pytest.raises(ValueError):
            step.command(now, odom, f, p, pts)


@pytest.mark.parametrize("barrier", [-1, 100, "wall"])
def test_nudge_cannot_cross_new_barrier(barrier):
    raw = np.zeros((80,80), np.int8)
    items = []
    if barrier == "wall":
        items.append(dict(kind="wall", points=[[.12, -.3], [.12,.3]]))
    else:
        raw[40, 42] = barrier
    f = Floor(raw, .04, [-1.6,-1.6], items)
    assert not ClearanceStep.choose(0., ZERO+(0.,), f, [0.,0.,0.], tight(), 1)


def test_backtrack_requires_continuous_trail_and_spacious_refuge(tmp_path):
    f = room(tmp_path).floor
    run = Exploration()
    for x in np.linspace(-1., 0., 21):
        run.remember((x, 0., 0.))
    assert .27 <= run.straight_back([0,0,0]) <= .32
    assert run.straight_back([0,0,1.57]) == 0
    q = run.refuge(f, [0,0,0])
    assert q and q[0] <= -.48
    run.returning = True
    run.record(q, True)
    assert run.pending_retry and not run.arrived and not run.visited
    run.remember((1.,1.,0.))
    assert len(run.trail) == 1
    assert run.refuge(f, [1.,1.,0.]) is None


def test_ranked_openings_retry_and_holes():
    grid = np.zeros((120, 140), np.int8)
    grid[:, :12] = grid[:, -12:] = -1
    grid[30:33, 35:39] = -1
    f = Floor(grid, .04, [0.,0.], [])
    assert not f.openings()[28:35, 33:41].any()
    p = [2.8, 2.4, 0.]
    goals = f.frontiers(p, [])
    assert len(goals) > 1 and goals[0][0] > p[0]
    run = Exploration()
    run.record(goals[0], False)
    assert math.dist(f.frontier(p, run.visited)[:2], goals[0][:2]) >= .32 - 1e-8
    assert run.revisit(f,p)
    assert run.revisit(f,p) is None
    run.record(goals[1], False)
    closed = Floor(np.zeros_like(grid), .04, [0.,0.], [])
    assert run.revisit(closed,p) is None


def test_survey_anticipates_late_corner_hit():
    points = np.full((100, 2), 1.)
    points[0] = [-.04271227, -.27672308]
    assert not any(blocked(points, 0., v) for v in (1.32, -1.32))
    assert not SurveyTurn.full_sweep(points, 1)
    assert SurveyTurn.choose(0., [0., 0., 0.], points, 1).direction == -1


def test_viewpoint_at_end_of_long_frontier():
    # Only the right end of this 47-cell opening is visible from a wide bay.
    # Testing every 12th pixel stops at column 46, too far from the bay.
    grid = np.full((90, 100), 100, np.int8)
    grid[50:, 10:57] = -1
    grid[44:50, 10:57] = 0
    grid[5:50, 54:95] = 0
    floor = Floor(grid, .04, [0, 0], [])
    goal = floor.frontier(floor.world(78, 20) + [0], [])
    assert goal is not None
    assert math.dist(goal[:2], floor.world(56, 49)) < .60
    assert floor.clearance[floor.cell(goal)[::-1]] >= .43
