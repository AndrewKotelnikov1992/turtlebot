import math

import numpy as np
import pytest
from robot_bringup.floor import Floor, annotation
from robot_bringup.motion import ZERO, Progress, blocked, dock, limited


def test_watchdog_velocity_limits():
    assert limited((0.16, 0.5), ZERO, 0.03) == ZERO
    assert limited(ZERO, (0.9, -2), 0.5) == pytest.approx((0.028, -0.112))
    with pytest.raises(ValueError):
        limited(ZERO, (math.nan, 0), 0.05)


def test_rear_switch_swept_area():
    pts = np.full((50, 2), 1.0)
    pts[0] = (-0.215, 0)
    assert blocked(pts, -0.05, 0)
    assert blocked(pts, 0, 0.4)
    assert not blocked(pts, 0.05, 0)
    pts[0] = (0.15, 0)
    assert blocked(pts, 0.15, 0)
    assert blocked(pts[:20], 0.03, 0)


def test_dock_and_flat_wall():
    v = np.linspace(-0.090, 0.090, 51)
    p = np.column_stack((-0.211 - np.maximum(0, abs(v) - 0.047), v))
    assert dock(p)["range_m"] == pytest.approx(0.211)
    p[:, 0] = -0.211
    assert dock(p) is None


def test_progress_timeout():
    watch = Progress()
    assert not watch.stalled(0, (0.1, 0), [0, 0, 0], ZERO)
    assert watch.stalled(1, (0.1, 0), [0, 0, 0], ZERO)
    assert not watch.stalled(2, ZERO, [0, 0, 0], ZERO)
    assert not watch.stalled(3, (0.1, 0), [0, 0, 0], ZERO)
    assert not watch.stalled(4, (0.1, 0), [0.1, 0, 0], ZERO)


def test_frontier_and_keepout(tmp_path):
    g = np.zeros((100, 140), np.int8)
    g[:, 110:] = -1
    f = Floor(g, 0.04, [-2, -2], [])
    target = f.frontier([0, 0, 0], [])
    assert target and f.valid(target)
    assert not f.valid([3.5, 0])
    wall = annotation({"kind": "wall", "name": "Стена", "points": [[1, -2], [1, 2]]})
    restricted = Floor(g, 0.04, [-2, -2], [wall])
    assert not restricted.allowed([0.85, 0])
    assert restricted.frontier([0, 0, 0], []) is None
    assert restricted.valid([0, 0])
    f.save(tmp_path)
    assert (tmp_path / "home.yaml").exists() and len(list(tmp_path.glob("*.pgm"))) == 1
    assert f.png().startswith(b"\x89PNG")


def test_room_proposal():
    data = np.zeros((90, 175), np.int8)
    data[:, 88] = 100
    data[38:52, 88] = 0
    f = Floor(data, 0.04, [0, 0], [])
    assert len(f.rooms()) == 2
    for room in f.rooms():
        annotation(room)


@pytest.mark.parametrize("point", [[float("nan"), 1], [0, 900], [1], ["0", 1]])
def test_invalid_coordinate(point):
    with pytest.raises(ValueError):
        annotation({"kind": "point", "name": "test", "points": [point]})


def test_room_goal_and_unreachable_room():
    data = np.zeros((100, 160), np.int8)
    data[:, 80] = 100
    floor = Floor(data, 0.04, [0, 0], [])
    rooms = sorted(floor.rooms(), key=lambda r: min(p[0] for p in r["points"]))
    assert floor.valid(floor.destination(rooms[0], [1, 1]))
    with pytest.raises(ValueError):
        floor.destination(rooms[1], [1, 1])


def test_reserve_requires_sustained_drop_and_approval():
    from robot_bringup.motion import Reserve

    reserve = Reserve()
    assert not reserve.due(12, 14.1)
    reserve.target = [0.5, 0, 0]
    assert not reserve.due(13, 14.3)
    assert not reserve.due(20, 14.5)
    assert not reserve.due(25, 14.2)
    assert reserve.due(33, 14.3)


def test_scan_coverage_wrap_and_partial():
    from robot_bringup.motion import coverage, project

    points = project(np.ones(454), 0, math.tau / 454)
    assert coverage(points)
    assert not coverage(points[55:-55])
    assert not coverage(np.vstack([points[:120], points[235:]]))


def test_manual_limits_and_release():
    manual = auto = ZERO
    for _ in range(20):
        manual = limited(manual, (1, -2), 0.05, manual=True)
        auto = limited(auto, (1, -2), 0.05)
    assert abs(manual[0]) + 0.12 * abs(manual[1]) == pytest.approx(0.5)
    assert manual[1] / manual[0] == pytest.approx(-1.6 / 0.5)
    assert auto == (0.18, -0.7)
    assert limited(manual, ZERO, 0.05, manual=True) == ZERO
    with pytest.raises(ValueError):
        limited(manual, (float("nan"), 0), 0.05, manual=True)


def test_rear_corridor_and_missing_returns():
    from robot_bringup.motion import rear_clear

    angles = np.linspace(-math.pi, math.pi, 450)
    pts = np.column_stack((np.cos(angles) - 0.0331, np.sin(angles)))
    assert rear_clear(pts, 0.12)
    assert not rear_clear(pts[np.abs(angles) < math.pi - 0.11], 0.12)
    pts[0] = (-0.425, 0.15)
    assert not rear_clear(pts, 0.12)
    assert rear_clear(pts, 0.05)
    pts[0] = (-0.210, 0)
    assert not rear_clear(pts, 0.01)


def test_reverse_checks_rotated_footprint_and_unknown_cells():
    data = np.zeros((100, 100), np.int8)

    def floor(items=()):
        return Floor(data, 0.04, [-2, -2], items)

    north = [0, 0, math.pi / 2]
    assert floor().rear_free(north, 0.12)
    assert not floor().rear_free([0, -1.7, math.pi / 2], 0.12)
    data[39, 53] = -1
    assert not floor().rear_free(north, 0.12)
    assert floor().rear_free([0, 0, 0], 0.12)
    data[39, 53] = 100
    assert not floor().rear_free(north, 0.12)
    data[39, 53] = 0
    wall = annotation(
        {"kind": "wall", "points": [[-1, -0.4], [1, -0.4]], "name": "Стена"}
    )
    assert not floor([wall]).rear_free(north, 0.12)


def test_recovery_patch_does_not_change_map(tmp_path):
    data = np.zeros((100, 100), np.int8)
    active = Floor(data, 0.04, [-2, -2], [], [(0.31, 0)])
    original = Floor(data, 0.04, [-2, -2], [])
    assert not active.valid([0.31, 0]) and original.valid([0.31, 0])
    assert active.png() == original.png() and not active.forbidden.any()
    active.save(tmp_path)
    assert (
        next(tmp_path.glob("floor-*.pgm")).read_bytes().endswith(bytes([254]) * 10000)
    )


def test_bounded_reverse():
    from robot_bringup.motion import Retreat

    move = Retreat(10, (0, 0, math.pi / 2), [1, 2, 0], None)
    assert move.patch == pytest.approx((0, 0.31))
    move.start = (1, 1, math.pi / 2)
    assert move.remaining(11, [1, 0.91, math.pi / 2]) == pytest.approx(0.03)
    assert move.remaining(12, [1, 0.87, math.pi / 2]) == 0
    for when, x, y, a in [
        (13, 1, 1, 0),
        (11, 1.04, 1, 0),
        (11, 1, 1.03, 0),
        (11, 1, 1, 0.2),
    ]:
        with pytest.raises(ValueError):
            move.remaining(when, [x, y, math.pi / 2 + a])


def test_mixed_stick_wheel_limits_and_ramp():
    current = ZERO
    for target in [(0.5, 0), (0, 1.6), (-0.5, -1.6), (0, -1.6), (-0.5, 0), (0.5, 0)]:
        for _ in range(40):
            v, w = limited(current, target, 0.05, manual=True)
            assert abs(v - current[0]) <= 0.65 * 0.05 + 1e-10
            assert abs(w - current[1]) <= 2.4 * 0.05 + 1e-10
            assert abs(v) + 0.120 * abs(w) <= 0.50000001
            current = v, w
        if not all(target):
            assert current == target
        assert limited(current, ZERO, 0.05, manual=True) == ZERO


def test_navigation_turn_can_start_without_fast_arcs():
    for sign in (-1, 1):
        command = ZERO
        for _ in range(14):
            command = limited(command, (0, 1.5 * sign), 0.05)
        assert command == (0, 1.5 * sign)
        assert limited(command, ZERO, 0.05) == ZERO
        for _ in range(20):
            command = limited(command, (0.15, sign), 0.05)
            assert not command[0] or abs(command[1]) <= 0.70
        assert command == (0.15, 0.70 * sign)


def test_time_to_start_rolling_is_independent_of_previous_turn():
    watch = Progress()
    standstill = [0, 0, 0]
    assert not watch.stalled(0, (0, 1.5), standstill, ZERO)
    assert not watch.stalled(0.8, (0.05, 0.22), standstill, ZERO)
    assert not watch.stalled(1.05, (0.115, 0.22), standstill, ZERO)
    assert watch.stalled(1.75, (0.115, 0.22), standstill, ZERO)


def test_reverse_allows_braking_distance_but_not_early_stall():
    from robot_bringup.motion import Retreat

    move = Retreat(0, (0, 0, 0), [1, 2, 0], None)
    move.start = (0, 0, 0)
    assert not move.complete(move.remaining(1, [-0.075, 0, 0]))
    assert move.complete(move.remaining(2.6, [-0.103, 0, 0]))
    assert move.complete(move.remaining(1.2, [-0.1, 0, 0]))
    with pytest.raises(ValueError, match="Время отката"):
        move.remaining(2.9, [-0.05, 0, 0])
    with pytest.raises(ValueError, match="отклонился"):
        move.remaining(1.2, [-0.11, 0.03, 0])


def test_frontier_requires_turning_space_only_at_destination():
    grid = np.zeros((90, 150), np.int8)
    grid[:, 120:] = -1
    grid[:38, 60:120] = 100
    grid[52:, 60:120] = 100
    robot = [1, 1.8, 0]
    # The 56 cm passage admits translation but the back corner can clip a wall.
    assert Floor(grid, 0.04, [0, 0], []).frontier(robot, []) is None
    grid[:, 85:120] = 0
    floor = Floor(grid, 0.04, [0, 0], [])
    goal = floor.frontier(robot, [])
    assert goal and goal[0] > 3.4
    x, y = floor.cell(goal)
    assert floor.clearance[y, x] >= 0.43


def test_stall_when_wheel_slips_and_slam_keeps_correcting():
    watch = Progress()
    for i in range(42):
        pose = [0.02 * (i % 5), 0, 0.04 * (i % 6)]
        assert watch.stalled(i / 10, (0.13, 0.05), pose, (0.045, -0.21)) == (i > 40)
    assert not watch.stalled(4.2, ZERO, pose, ZERO)
    for i in range(100):
        assert not watch.stalled(4.3 + i / 10, (0.13, 0), [i * 0.004, 0, 0], (0.04, 0))


def test_reverse_requires_a_measured_change_not_just_ticks():
    from robot_bringup.motion import Retreat

    angles = np.arange(0, math.tau, 0.013)
    rays = np.column_stack([np.cos(angles), np.sin(angles)])
    room = rays / np.max(np.abs(rays), axis=1)[:, None]
    move = Retreat(0, (0, 0, 0), [1, 2, 0], None)
    move.start_scan = room
    noise = np.random.default_rng(42).normal(0, 0.004, room.shape)
    assert not move.scan_confirms_reverse(room + noise)
    assert not move.scan_confirms_reverse(room + noise - [0.1, 0])
    assert not move.scan_confirms_reverse(room[:150])
    angle = 0.08
    c, s = math.cos(angle), math.sin(angle)
    moved = (room + [0.10, 0]) @ np.array([[c, -s], [s, c]])
    assert move.scan_confirms_reverse(moved + noise)


def test_lidar_pose_round_trip_during_pivot():
    from robot_bringup.motion import LIDAR_X, offset_pose

    start = [1.1, 2.2, 0.4]
    end = [1.1, 2.2, 0.5]
    sensor = offset_pose(end, LIDAR_X)
    assert math.dist(offset_pose(start, LIDAR_X)[:2], sensor[:2]) > 0.003
    assert offset_pose(sensor, -LIDAR_X) == pytest.approx(end)


def test_recent_rear_returns_fill_small_gaps_but_never_hide_obstacles():
    from robot_bringup.motion import RearView, rear_clear

    a = np.linspace(-math.pi, math.pi, 450)
    full = np.column_stack((-np.cos(a) - 0.0331, np.sin(a)))
    left = full[np.abs(a - 0.55) > 0.115]
    center = full[np.abs(a) > 0.13]
    assert not rear_clear(left, 0.12) and not rear_clear(center, 0.12)
    view = RearView()
    view.add(1.0, [0, 0, 0], left)
    assert view.status(1.01, 0.12) is None
    view.add(1.14, [-0.01, 0, 0.01], center)
    assert view.status(1.15, 0.12) is True
    assert view.status(1.35, 0.12) is None
    view.add(1.36, [-0.02, 0, 0], np.vstack((left, [-0.4, 0.13])))
    assert view.status(1.37, 0.12) is False
    view.add(1.45, [-0.03, 0, 0], full)
    assert view.status(1.46, 0.12) is False
    assert view.status(1.8, 0.12) is None


def test_rear_history_cannot_bridge_large_gaps_or_pose_jumps():
    from robot_bringup.motion import RearView

    a = np.linspace(-math.pi, math.pi, 450)
    full = np.column_stack((-np.cos(a) - 0.0331, np.sin(a)))
    for pose, gap in [([0, 0, 0], 0.24), ([0, 0, 0.2], 0.11), ([0.1, 0, 0], 0.11)]:
        view = RearView()
        view.add(1, [0, 0, 0], full)
        view.add(1.12, pose, full[np.abs(a) > gap])
        assert view.status(1.13, 0.12) is None


def test_trip_start_requires_recent_stationary_turn_projections():
    from robot_bringup.motion import TripStart

    origin = (0.8, 0.3, 0.1)
    start = TripStart(1.0, origin)
    pivot = [origin[:2]] * 7
    start.observe(1.1, pivot)
    assert not start.blocked(1.2, origin)
    start.observe(1.2, pivot)
    assert start.blocked(1.25, origin)
    assert not start.blocked(1.25, (0.85, 0.3, 0.1))
    assert not start.blocked(1.25, (0.8, 0.3, 0.19))
    assert not start.blocked(1.7, origin)
    start.observe(1.8, pivot + [(0.8, 0.35)])
    assert not start.blocked(1.85, origin)
    start.observe(2.98, pivot)
    start.observe(3.05, pivot)
    assert not start.blocked(3.06, origin)


def test_kitchen_turn_needs_reverse_and_a_clear_sweep_on_the_right():
    from robot_bringup.motion import turnaround

    angles = np.linspace(-math.pi, math.pi, 400)
    walls = np.column_stack((np.cos(angles), np.sin(angles)))
    scans = np.vstack((walls, [-0.168, -0.311], [-0.013, -0.291], [0.252, 0.024], [0.25, 0.11]))
    plan = [[0, 0], [-0.3, 0.03], [-0.5, 0.05]]
    assert turnaround(scans, [0, 0, 0], plan) == 0
    assert turnaround(scans + [0.18, 0], [-0.18, 0, 0], plan) == -1
    assert turnaround(walls, [0, 0, 0], plan) == 1
    assert turnaround(walls, [0, 0, 0], [[0.5, 0.1]]) == 0
    assert turnaround(walls[:80], [0, 0, 0], plan) == 0


def test_longer_turnaround_reverse_checks_actual_distance_and_lidar():
    from robot_bringup.motion import Retreat

    turn = Retreat(0, [0, 0, 0], [-1, 0, 0], None, trip_path=[[-0.4, 0]])
    turn.distance, turn.release = 0.20, 0.18
    turn.start = (0, 0, 0)
    assert not turn.complete(turn.remaining(1.0, [-0.10, 0, 0]))
    assert turn.complete(turn.remaining(2.0, [-0.18, 0, 0]))
    angles = np.arange(0, math.tau, 0.013)
    rays = np.column_stack([np.cos(angles), np.sin(angles)])
    turn.start_scan = rays / np.max(np.abs(rays), axis=1)[:, None]
    assert turn.scan_confirms_reverse(turn.start_scan + [0.18, 0.0])
    assert not turn.scan_confirms_reverse(turn.start_scan)
