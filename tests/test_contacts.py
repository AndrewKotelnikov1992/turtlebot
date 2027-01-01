import math

import numpy as np
import pytest

from robot_bringup.floor import ContactMemory, Exploration, Floor
from robot_bringup.motion import ZERO, RearView, Retreat, blocked, limited, offset_pose


def floor(memory):
    return Floor(np.zeros((132, 132), np.int8), .04, [-2.167, -2.153], [],
                 contacts=memory.polygons)


@pytest.mark.parametrize("heading", np.linspace(-math.pi, math.pi, 16, endpoint=False))
def test_low_contact_blocks_another_approach_but_allows_retreat(heading):
    memory = ContactMemory()
    pose = [.299, .328, heading]
    memory.add(1, pose)
    f = floor(memory)
    assert f.rear_free(pose, .30)
    assert not f.forward_free(pose, .06)
    assert not f.valid(offset_pose(pose, .05))
    assert f.valid(offset_pose(pose, -.28))
    x, y = f.cell(offset_pose(pose, .17))
    assert f.grid[y, x] == 100 and f.raw[y, x] == 0
    assert not f.forbidden.any()
    rays = np.column_stack((np.cos(np.arange(100)), np.sin(np.arange(100))))
    assert not blocked(rays, .15, 0)
    assert blocked(f.with_contacts(rays, pose), .15, 0)
    assert not blocked(f.with_contacts(rays, pose), -.1, 0)
    assert not blocked(f.with_contacts(rays, offset_pose(pose, -.28)), 0, 1)
    assert blocked(f.with_contacts(rays[:10], pose), .15, 0)


def test_temporary_contacts_expire_independently_and_do_not_change_saved_map(tmp_path):
    memory = ContactMemory()
    before = floor(memory)
    memory.add(1, [0, 0, 0])
    memory.add(11, [0, .01, 0])
    memory.add(101, [1, 0, 0])
    assert len(memory.polygons) == 2
    assert memory.near([0, 0, 0])
    assert not memory.near([1, 1, 0])
    assert not memory.expire(302)
    active = floor(memory)
    assert active.png() == before.png()
    active.save(tmp_path)
    assert next(tmp_path.glob("floor-*.pgm")).read_bytes().endswith(bytes([254]) * (132 * 132))
    assert memory.expire(311)
    assert not memory.near([0, 0, 0])
    assert memory.near([1, 0, 0])
    assert memory.expire(401) and not memory
    assert np.array_equal(floor(memory).grid, before.grid)


def test_low_contact_blocks_frontier_across_doorway_but_keeps_side_route():
    grid = np.zeros((120, 160), np.int8)
    grid[:, 60:65] = 100
    grid[54:66, 60:65] = 0
    grid[:, 140:] = -1
    robot = [1, 2.4, 0]
    memory = ContactMemory()
    memory.add(0, [2.33, 2.4, 0])
    assert Floor(grid, .04, [0, 0], []).frontier(robot, [])
    def goal():
        return Floor(grid, .04, [0, 0], [], contacts=memory.polygons).frontier(robot, [])
    assert goal() is None
    grid[15:38, 60:65] = 0
    assert goal()[0] > 4


def test_retrace_only_if_known_and_clear_and_budget_not_reset_by_merged_contacts():
    run = Exploration()
    for x in [0, .05, .1, .15, .20, .25, .30]:
        run.remember([x, 0, 0])
    known = run.straight_back([.30, 0, 0])
    for reachable, limit, expected in ((known, .31, .28), (known, .25, .22),
                                       (.278, .31, .27), (known, .265, .24),
                                       (.18, .31, .16), (.12, .31, .10), (known, .12, .10)):
        r = Retreat(0., [.30, 0, 0], [1, 0, 0], None, contact=True)
        r.retrace(reachable, lambda d: d <= limit)
        assert r.release == pytest.approx(expected)
        assert r.distance == pytest.approx(expected + .02)
    assert run.allow_detour((0, 0))
    assert run.allow_detour((0, .01))
    assert not run.allow_detour((0, .02))
    for n in range(1, 5):
        assert run.allow_detour((n, 0))
    assert not run.allow_detour((5, 0))


def test_dock_limits_release_to_observed_travel_with_room_to_brake():
    pose = [.0095, 0., 0.]
    run = Exploration()
    for advance in (-.18, -.12, -.06, 0.):
        run.remember(offset_pose(pose, advance))
    memory = ContactMemory()
    memory.add(0, pose)
    grid = np.zeros((100, 100), np.int8)
    grid[50, 40] = 100  # cell edge 369.5 mm behind axle
    f = Floor(grid, .04, [-2., -2.], [], contacts=memory.polygons)
    angles = np.linspace(-math.pi, math.pi, 450)
    points = np.column_stack((-np.cos(angles) - .0331, np.sin(angles)))
    points = np.vstack((points, [-.419, .01]))
    view = RearView()
    view.add(1., pose, points)
    assert not f.rear_free(pose, .05)
    assert f.rear_free(pose, .047)
    assert not view.status(1., .12)
    move = Retreat(1., pose, [1., 0., 0.], None, contact=True)
    assert move.select_distance(run.straight_back(pose),
                                lambda d: f.rear_free(pose, d) and view.status(1., d))
    assert move.release == pytest.approx(.035)
    assert move.distance == pytest.approx(.047)
    assert move.speed == pytest.approx(.04)
    move.start = pose
    cmd = ZERO
    travel = 0.
    for i in range(60):
        current = offset_pose(pose, -travel)
        remaining = move.remaining(1. + i * .05, current)
        assert f.rear_free(current, remaining)
        if move.complete(remaining):
            break
        cmd = limited(cmd, (-move.command_speed(remaining), 0.), .05)
        assert .55 * abs(cmd[0]) <= remaining + 1e-9
        assert not blocked(points + [travel, 0], *cmd)
        travel -= .05 * cmd[0]
    assert move.release <= travel < move.distance
    assert blocked(f.with_contacts(points + [travel, 0], current), .01, 0)
    with pytest.raises(ValueError, match="Время отката"):
        move.remaining(4., pose)


def test_short_release_requires_history_and_complete_rear_rays():
    pose = (0., 0., 0.)
    angles = np.linspace(-math.pi, math.pi, 450)
    rays = np.column_stack((-np.cos(angles) - .0331, np.sin(angles)))
    view = RearView()
    view.add(1., pose, rays)
    view.add(1.1, pose, rays[np.abs(angles) > .25])
    move = Retreat(1., pose, [1., 0., 0.], None, contact=True)
    assert not move.select_distance(.20, lambda d: d < .05 and view.status(1.1, d))
    assert not move.select_distance(.02, lambda d: d < .05)
    assert not move.select_distance(.20, lambda d: d < .042)
    assert not Retreat(1., pose, None, None).select_distance(.20, lambda d: d < .05)
    assert move.select_distance(.20, lambda d: d < .25)
    assert move.release == .16


def test_contact_survey_requires_a_clear_sweep_and_unused_side():
    pose = [.0095, 0., 0.]
    memory = ContactMemory()
    memory.add(0, pose)
    f = Floor(np.zeros((100, 100), np.int8), .04, [-2., -2.], [],
              contacts=memory.polygons)
    angles = np.linspace(-math.pi, math.pi, 450)
    rays = np.column_stack((np.cos(angles) - .0331, np.sin(angles)))

    def after(distance, actions, scan=rays):
        points = f.with_contacts(scan, offset_pose(pose, -distance))
        return Retreat.after_contact(points, actions)

    assert after(.035, [0, 1, -1]) is None
    assert after(.16, [0, 1, -1]) == 1
    assert after(.16, [0, -1]) == -1
    assert after(.16, [0]) == 0
    assert after(.16, [0, 1, -1], rays[:10]) is None
    assert after(.16, [0, 1, -1], np.vstack((rays, [.095, 0]))) is None
    assert after(.28, [0, 1, -1]) == 0


@pytest.mark.parametrize("heading", np.linspace(-math.pi, math.pi, 32, endpoint=False))
def test_rear_cell_projection_keeps_every_swept_corner(heading):
    pose = (.011, -.009, heading)
    # Construct world points just inside the physical sweep, independently
    # of the projection used by rear_free. Each containing cell must block it.
    c, s = math.cos(heading), math.sin(heading)
    f = Floor(np.zeros((60, 60), np.int8), .04, [-1.2, -1.2], [])
    for back in (.0001, .2, .3669):
        for side in (-.1699, .1699):
            i, j = f.cell((pose[0] - back*c - side*s, pose[1] - back*s + side*c))
            f.free[j, i] = False
            assert not f.rear_free(pose, .047)
            f.free[j, i] = True
