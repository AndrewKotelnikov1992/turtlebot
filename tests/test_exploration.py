import math

import numpy as np
import pytest

from robot_bringup.floor import Exploration, Floor
from robot_bringup.motion import SurveyTurn, ZERO, blocked, can_end_departure


def pocket():
    # A 52 cm starting bay, a short 36 cm neck and a room beyond it.
    grid = np.full((80, 110), 100, np.int8)
    grid[34:47, 5:18] = 0
    grid[36:45, 18:21] = 0
    grid[5:75, 21:90] = 0
    grid[:, 90:] = -1
    return grid


def test_frontier_beyond_small_starting_pocket():
    f = Floor(pocket(), 0.04, [0, 0], [])
    pose = f.world(14, 40) + [0]
    goal = f.frontier(pose, [])
    assert goal and goal[0] > 2.5
    x, y = f.cell(goal)
    assert f.clearance[y, x] >= 0.43


@pytest.mark.parametrize("barrier", [-1, 100, "wall", "patch", "narrow", "far"])
def test_nearby_frontier_cannot_jump_barrier(barrier):
    grid = pocket()
    items, avoid = [], []
    if barrier == "wall":
        items = [dict(kind="wall", points=[[0.76, 0], [0.76, 3.2]])]
    elif barrier == "patch":
        avoid = [[0.76, 1.62]]
    elif barrier == "narrow":
        grid[36:38, 18:21] = grid[43:45, 18:21] = 100
    elif barrier == "far":
        grid[5:75, 21:45] = 100
        grid[36:45, 21:45] = 0
    else:
        grid[:, 19] = barrier
    f = Floor(grid, 0.04, [0, 0], items, avoid)
    assert f.frontier(f.world(14, 40) + [0], []) is None


def test_completion_requires_arrival_and_fresh_map_checks():
    run = Exploration()
    assert run.empty(1, 1) is None
    assert run.empty(2, 1) is None
    assert run.empty(3, 2) is None
    assert run.empty(4, 3) == "blocked"
    for success, expected in [(False, "blocked"), (True, "complete"), (False, "blocked")]:
        run.record([1, 2, 0], success)
        assert run.empty(5, 4) is None
        assert run.empty(6, 5) is None
        assert run.empty(7, 6) == expected
    run.record([2, 2, 0], True)
    assert run.empty(8, 7) is None
    assert run.empty(14, 7) == "stale"


def test_survey_turn_checks_lidar_wraparound_drift_and_timeout():
    points = np.full((80, 2), 1.0)
    odom = [0, 0, 3.0]
    turn = SurveyTurn.choose(0, odom, points)
    assert turn.command(0, odom) == (0, 1.32)
    assert turn.command(1, [0, 0, 3.52 - math.tau]) == ZERO
    for now, pose in [(4, odom), (1, [0.07, 0, 3]), (1, [0, 0, 2.8])]:
        with pytest.raises(ValueError):
            turn.command(now, pose)
    # A full-rate sweep can encounter a contact that a slower probe would miss.
    points[0] = [-0.095, -0.285]
    assert SurveyTurn.choose(0, odom, points).direction == -1
    points[0] = [-0.21, -0.18]
    assert SurveyTurn.choose(0, odom, points).direction == -1
    points[1] = [-0.21, 0.18]
    assert SurveyTurn.choose(0, odom, points) is None
    assert SurveyTurn.choose(0, odom, points[:10]) is None


def test_survey_step_only_in_known_corridor_and_never_completes_mission():
    grid = np.full((80, 80), -1, np.int8)
    grid[32:48, :] = 0
    f = Floor(grid, 0.04, [0, 0], [])
    pose = [1.0, 1.6, 0]
    assert f.frontier(pose, []) is None
    goal = f.survey_goal(pose)
    assert goal == pytest.approx([1.32, 1.6, 0])
    run = Exploration(rescanned=True)
    run.survey_step = True
    run.record(goal, True)
    assert [run.empty(i, i) for i in range(3)] == [None, None, "blocked"]
    for barrier in [100, -1]:
        grid[:, 29] = barrier
        assert Floor(grid, 0.04, [0, 0], []).survey_goal(pose) is None
    assert Floor(np.zeros_like(grid), 0.04, [0, 0], []).survey_goal(pose) is None


def test_start_uses_containing_cell_at_fractional_origin():
    # The nearest grid intersection (87, 121) was encircled by lethal costs.
    floor = Floor(np.zeros((194, 179), np.int8), 0.04, [-2.8536245, -5.0045253], [])
    assert floor.cell([0.6218605, -0.175247, 0.262]) == (86, 120)


def test_failed_frontiers_reopen_without_false_completion():
    run = Exploration()
    run.record([1, 0, 0], True)
    run.record([2, 0, 0], False)
    run.record([3, 0, 0], False)
    assert run.maneuvers([1, 0, 0]) == [0, 1, -1]
    run.repositions.append(((1, 0), 1))
    run.retry_failed(7)
    assert run.wait_revision == 7 and run.visited == [[1, 0, 0]]
    assert [run.empty(i, i) for i in (8, 9, 10)] == [None, None, "blocked"]
    run.record([2, 0, 0], False)
    assert run.maneuvers([1.1, 0, 1]) == [0, -1]
    assert run.maneuvers([1.5, 0, 1], blocked_turn=-1) == [0, 1]
    run.repositions.extend([((1.1, 0), 0), ((1.2, 0), -1)])
    assert not run.maneuvers([1, 0, 1])
    assert run.maneuvers([3, 0, 1]) == [0, 1, -1]
    run.repositions.extend([((3, 0), 0)] * 3)
    assert not run.maneuvers([6, 0, 1])
    run.record([3, 0, 0], True)
    assert [run.empty(i, i) for i in (11, 12, 13)] == [None, None, "complete"]


def test_partial_departure_needs_dock_clearance_and_room_to_turn():
    angles = np.linspace(-math.pi, math.pi, 180)
    points = np.vstack((np.column_stack((np.cos(angles), np.sin(angles))), [0.175, 0.158]))
    dock = {"range_m": 0.372}
    assert blocked(points, 0.075, 0)
    assert can_end_departure(0.16, points, dock)
    assert not can_end_departure(0.09, points, dock)
    assert not can_end_departure(0.16, points, None)
    assert not can_end_departure(0.16, points, {"range_m": 0.33})
    assert not can_end_departure(0.16, points[:100], dock)
    assert not can_end_departure(0.16, np.vstack((points, [-0.20, 0])), dock)
