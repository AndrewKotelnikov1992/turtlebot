"""Exercise the mission owner with synthetic lidar returns and no ROS transport."""

import importlib.util
import math
import sys
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from robot_bringup.floor import ContactMemory, Exploration, Floor
from robot_bringup.motion import ZERO, Progress, RearView, Reserve


@pytest.fixture(scope="module")
def home():
    # Load a private copy, so these stand-ins never replace a running ROS node.
    modules = {name: Mock() for name in (
        "rclpy", "rclpy.action", "rclpy.qos", "action_msgs.msg",
        "ament_index_python.packages", "geometry_msgs.msg", "nav2_msgs.action",
        "nav_msgs.msg", "sensor_msgs.msg", "slam_toolbox.srv", "std_msgs.msg",
        "std_srvs.srv", "tf2_ros", "robot_bringup.draft",
    )}
    modules["rclpy.node"] = SimpleNamespace(Node=object)
    spec = importlib.util.find_spec("robot_bringup.home")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def robot(home, monkeypatch):
    node = home.Home.__new__(home.Home)
    node.mode = "explore"
    node.goal, node.goal_handle, node.nav_result = [1.4, -.05, 0.], Mock(), Future()
    node.sequence = node.revision = 1
    node.exploring = node.ready = node.mapping = node.fw = True
    node.guard = SimpleNamespace(lost=False)
    node.voltage = 15.
    node.updating = lambda: False
    node.exploration, node.reserve, node.progress = Exploration(), Reserve(), Progress()
    node.avoid, node.contacts = [], ContactMemory()
    node.step = node.settling = node.departure = node.survey = node.blocked_turn = None
    node.pending_initial = node.draft = node.return_at = node.recovery = None
    node.nav = (.135, 0.)
    node.last = node.speed = ZERO
    node.nav_until = node.recheck = node.led_check = 20.
    node.blocked_at = node.goal_at = 1.
    node.last_tick = 3.95
    node.scan_at = node.odom_at = node.power_at = 4.
    monkeypatch.setattr(home, "clock", lambda: 4.)
    node.get_logger = Mock()
    node.output, node.navigate, node.event, node.map_update = Mock(), Mock(), Mock(), Mock()
    node.pose = node.odom_pose = [0., 0., 0.]
    # Reflector at the left front corner, dock close enough to rule out
    # a normal retreat. The known floor to the right is open.
    angles = np.linspace(-math.pi, math.pi, 455)
    rays = np.column_stack((np.cos(angles) - .0331, np.sin(angles)))
    node.points = np.vstack((rays, [.132, .15], [-.419, 0.]))
    node.rear_view = RearView()
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(nanoseconds=int(node.scan_at * 1e9))
    )
    node.observation = {"range_m": .419}
    grid = np.zeros((120, 120), np.int8)
    grid[63, 63] = grid[60, 49] = 100
    node.map_msg = object()
    node.floor = Floor(grid, .04, [-2.4, -2.4], [])
    return node


def blocked_start(home, robot):
    handle, result, goal = robot.goal_handle, robot.nav_result, robot.goal
    robot.tick()
    handle.cancel_goal_async.assert_called_once()
    assert robot.mode == "recover" and robot.goal is None
    assert robot.recovery.visible and not robot.recovery.contact
    assert robot.nav_result is None and goal in robot.exploration.deferred
    # No motion until the action has released control and the scan is fresh.
    robot.scan_at = 4.85
    robot.rear_view.add(robot.scan_at, robot.odom_pose, robot.points)
    robot.retreat(4.9, .05)
    assert robot.mode == "recover" and robot.survey is None
    result.set_result(SimpleNamespace(status=home.GoalStatus.STATUS_CANCELED))
    robot.retreat(4.95, .05)
    assert robot.mode == "detour" and robot.recovery.start is None
    assert not robot.avoid and not robot.contacts
    robot.map_update.assert_not_called()
    assert all(call.args == (ZERO,) for call in robot.output.call_args_list)


def test_visible_block_escapes_right_without_inventing_a_wall_or_resending_goal(
    home, robot, monkeypatch
):
    blocked_start(home, robot)
    robot.scan_at = robot.next_goal
    robot.retry_frontier(robot.next_goal + .01)
    assert robot.mode == "explore" and robot.exploring
    assert robot.survey.direction == -1
    assert robot.goal is None and robot.recovery is None
    assert not robot.avoid and not robot.contacts
    assert robot.exploration.repositions == [((0., 0.), -1)]
    robot.last_tick = robot.odom_at = robot.power_at = robot.scan_at + .01
    monkeypatch.setattr(home, "clock", lambda: robot.scan_at + .06)
    robot.tick()
    v, w = robot.output.call_args.args[0]
    assert v == 0. and w < 0.
    robot.navigate.assert_not_called()


def test_visible_recovery_uses_the_new_scan_before_turning(home, robot):
    blocked_start(home, robot)
    robot.points = np.vstack((robot.points, [.09, 0.]))
    robot.scan_at = robot.next_goal
    robot.retry_frontier(robot.next_goal + .01)
    assert robot.survey is None
    assert not robot.avoid and not robot.contacts
    robot.navigate.assert_not_called()
    assert all(call.args == (ZERO,) for call in robot.output.call_args_list)


def test_visible_recovery_never_turns_on_the_pre_cancel_scan(home, robot):
    blocked_start(home, robot)
    robot.retry_frontier(robot.next_goal + .01)
    assert robot.mode == "idle" and robot.survey is None
    robot.navigate.assert_not_called()
    assert all(call.args == (ZERO,) for call in robot.output.call_args_list)


def test_stop_cancels_pending_visible_recovery(home, robot):
    blocked_start(home, robot)
    robot.stop("Стоп")
    robot.tick()
    assert robot.mode == "idle" and not robot.exploring
    assert robot.survey is None and robot.recovery is None
    robot.navigate.assert_not_called()
    assert all(call.args == (ZERO,) for call in robot.output.call_args_list)


def test_slip_keeps_the_contact_even_when_lidar_sees_a_side_exit(home, robot):
    result = robot.nav_result
    robot.last = (.135, 0.)
    robot.odometry_source(SimpleNamespace(data="slip"))
    assert robot.recovery.contact and not robot.recovery.visible
    assert robot.contacts.near(robot.pose)
    robot.map_update.assert_called_once_with(robot.map_msg)
    robot.scan_at = 4.85
    result.set_result(SimpleNamespace(status=home.GoalStatus.STATUS_CANCELED))
    robot.retreat(4.95, .05)
    assert robot.mode == "idle" and robot.contacts.near(robot.pose)
    assert robot.survey is None and not robot.avoid
    robot.navigate.assert_not_called()


def tight_start(robot):
    robot.goal = robot.goal_handle = robot.nav_result = None
    robot.observation = None
    robot.blocked_at = 0.
    robot.next_goal = 0.
    # Four walls keep yaw observable during scan matching.
    rays = robot.points[:-2] + [.0331, 0.]
    robot.points[:-2] = rays / np.max(np.abs(rays), axis=1, keepdims=True) - [.0331, 0.]
    # A thin support now closer to the centre, after an unhelpful pivot.
    robot.points[-2] = [.157, .066]
    robot.points[-1] = [-.365, .175]
    raw = np.zeros((120, 120), np.int8)
    raw[64, 50] = raw[55, 55] = 100
    robot.floor = Floor(raw, .04, [-2.382, -2.405], [])
    robot.rear_view.add(robot.scan_at, robot.odom_pose, robot.points)


def test_tight_start_rechecks_both_the_reverse_and_the_turn(robot):
    tight_start(robot)
    assert not robot.reverse_status(.042)
    assert robot.release_status(.042)
    assert robot.clear_start(4.)
    assert robot.recovery.release == .03 and robot.recovery.distance == .042
    assert robot.mode == "recover" and not robot.survey
    robot.retreat(4.05, .05)
    assert -.04 <= robot.output.call_args.args[0][0] < 0.
    robot.odom_pose = robot.pose = [-.03, 0., 0.]
    robot.points = robot.points + [.03, 0.]
    robot.scan_at = 4.85
    robot.rear_view.add(robot.scan_at, robot.odom_pose, robot.points)
    robot.retreat(4.85, .05)
    assert robot.mode == "detour" and robot.output.call_args.args == (ZERO,)
    robot.scan_at = robot.next_goal
    robot.retry_frontier(robot.next_goal)
    assert robot.survey and robot.survey.direction == -1 and robot.survey.angle == .90, robot.event.call_args
    assert robot.survey.command(6., [-.03, 0., -.5]) == (0., -.65)
    assert robot.survey.command(7.5, [-.03, 0., -.91]) == ZERO
    assert not robot.avoid and not robot.contacts
    robot.navigate.assert_not_called()


@pytest.mark.parametrize("reason", ["dock", "rear", "unknown", "stale", "blocked", "budget", "contact"])
def test_no_compact_start_without_a_verified_exit(robot, reason):
    tight_start(robot)
    if reason == "dock":
        robot.observation = {"range_m": .40}
    if reason == "rear":
        robot.points[-1] = [-.361, .17]
    if reason in ("unknown", "blocked"):
        raw = robot.floor.raw.copy()
        if reason == "unknown":
            raw[64, 50] = -1
        else:
            raw[60, 52] = 100
        robot.floor = Floor(raw, .04, robot.floor.origin, [])
    if reason == "stale":
        robot.scan_at += .32
    if reason == "budget":
        robot.exploration.detours = [(.31, 0.)] * 2
    if reason == "contact":
        robot.contacts.add(3.9, robot.pose)
    assert not robot.clear_start(4.)
    assert not robot.recovery and not robot.survey
    robot.output.assert_not_called()


def test_interrupted_short_release_cannot_start_a_turn(robot):
    tight_start(robot)
    assert robot.clear_start(4.)
    robot.points[-1] = [-.34, .12]
    robot.retreat(4.05, .05)
    assert robot.mode == "idle" and robot.output.call_args.args == (ZERO,)
    assert not robot.recovery and not robot.survey


def test_encoder_only_release_does_not_authorize_rotation(robot):
    tight_start(robot)
    assert robot.clear_start(4.)
    robot.odom_pose = [-.03, 0., 0.]
    robot.retreat(4.85, .05)
    robot.scan_at = robot.next_goal
    robot.retry_frontier(robot.next_goal)
    assert robot.mode == "idle" and not robot.survey
    assert robot.output.call_args.args == (ZERO,)


def test_release_length_and_sweep_depend_on_the_scan(robot):
    tight_start(robot)
    robot.points[-2] = [.135, .071]
    # The 3 cm release leaves the corner blocked. A 5 cm release would
    # open it but the rear beam cuts into its extra braking distance.
    assert not robot.clear_start(4.)
    robot.points[-1] = [-.45, .175]
    assert robot.clear_start(4.)
    assert robot.recovery.release == .05 and robot.recovery.distance == .062
    robot.stop("Стоп")
    assert robot.recovery is None and not robot.survey


@pytest.mark.parametrize("side", [-1, 1])
def test_first_turn_points_away_from_a_visible_support(robot, side):
    robot.goal = robot.goal_handle = robot.nav_result = None
    robot.points[-2] = [.132, side * .15]
    if side < 0:
        robot.floor = Floor(robot.floor.raw[::-1].copy(), .04, robot.floor.origin, [])
    assert robot.clear_start(4.)
    assert robot.survey.direction == -side and robot.survey.angle == .50
    assert robot.recovery is None
    assert not robot.clear_start(4.1)
    assert not robot.avoid and not robot.contacts


def test_compact_reverse_keeps_the_footprint_and_the_full_lidar_margin(robot):
    tight_start(robot)
    # This return is outside the padded body but inside the wider lidar guard.
    robot.points[-1] = [-.355, .174]
    assert robot.floor.rear_free(robot.pose, .042, compact=True)
    assert not robot.release_status(.042)
    grid = robot.floor.raw.copy()
    grid[63, 53] = 100
    floor = Floor(grid, .04, robot.floor.origin, [])
    assert not floor.rear_free(robot.pose, .042, compact=True)
    assert not robot.floor.rear_free(robot.pose, .063, compact=True)


def test_five_ros_grid_cells_really_are_twenty_centimetres():
    grid = np.zeros((60, 60), np.int8)
    grid[25] = 100
    f = Floor(grid, float(np.float32(.04)), [0., 0.], [])
    assert f.valid(f.world(30, 30))
    assert not f.valid(f.world(30, 29))
    smaller = Floor(grid, .0399, [0., 0.], [])
    assert not smaller.valid(smaller.world(30, 30))


def test_survey_prefers_straight_view_over_turning_around_a_near_leg():
    grid = np.full((100, 140), -1, np.int8)
    grid[32:68, :] = 0
    grid[61, 56] = 100
    floor = Floor(grid, .02, [-.8, -1.], [])
    assert floor.survey_goal((0., 0., 0.)) == pytest.approx([.48, 0., 0.])
    grid[:, 59] = -1
    assert Floor(grid, .02, [-.8, -1.], []).survey_goal((0., 0., 0.)) is None


def test_corridor_retries_need_new_map_and_real_progress_and_never_complete():
    run = Exploration(rescanned=True)
    grid = np.full((80, 140), -1, np.int8)
    grid[32:48, :] = 0
    floor = Floor(grid, .04, [0., 0.], [])
    pose = [1., 1.6, 0.]
    goal = run.next_view(floor, pose, 1)
    assert goal is not None
    run.record(goal, False)
    assert not run.next_view(floor, pose, 2)
    assert not run.next_view(floor, [1.16, 1.6, 0.], 2)
    assert not run.next_view(floor, [1.24, 1.6, 0.], 1)
    for i in (1, 2):
        goal = run.next_view(floor, [1. + i*.24, 1.6, 0.], i + 1)
        assert goal is not None
        run.record(goal, True)
    assert not run.next_view(floor, [1.72, 1.6, 0.], 4)
    assert not run.arrived
    assert [run.empty(i, i) for i in range(3)] == [None, None, "blocked"]
