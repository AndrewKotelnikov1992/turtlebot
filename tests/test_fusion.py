"""Known body trajectories with independent encoder measurements."""

import math

import numpy as np
import pytest
from robot_bringup.fusion import Fusion, relative
from robot_bringup.motion import Retreat, project


def scan(pose=(0.0, 0.0, 0.0), *, corridor=False, noise=None):
    x, y, a = pose
    theta = np.linspace(-math.pi, math.pi, 455) + a
    x -= 0.0331 * math.cos(a)
    y -= 0.0331 * math.sin(a)
    dx, dy = np.cos(theta), np.sin(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        ranges = np.where(dy > 0, (1.3 - y) / dy, (-1 - y) / dy)
        if not corridor:
            ranges = np.minimum(ranges, np.where(dx > 0, (3 - x) / dx, (-2 - x) / dx))
    if noise is not None:
        ranges += noise.normal(0.0, 0.005, len(dx))
        ranges[noise.random(len(dx)) < 0.04] = np.inf
    return project(ranges, -math.pi, math.tau / 454)


def test_short_release_requires_measured_translation_in_observable_scans():
    rng = np.random.default_rng(20261221)
    move = Retreat(0., [0., 0., 0.], None, None, contact=True)
    assert move.select_distance(.08, lambda d: d < .05)
    move.start_scan = scan(noise=rng)
    assert move.scan_confirms_reverse(scan((-.035, .001, .01), noise=rng))
    for pose in [(0., 0., 0.), (0., 0., .05), (-.01, 0., 0.), (.035, 0., 0.),
                 (-.035, .025, 0.), (-.10, 0., 0.)]:
        assert not move.scan_confirms_reverse(scan(pose, noise=rng))
    move.start_scan = scan(corridor=True)
    assert not move.scan_confirms_reverse(scan((-.035, 0., 0.), corridor=True))


@pytest.mark.parametrize(
    "step", [(0.023, 0.0, 0.0), (-0.014, 0.0, 0.0), (0.0, 0.0, 0.09)]
)
def test_stuck_wheels_do_not_move_body(step):
    f = Fusion()
    rng = np.random.default_rng(2026)
    flagged = False
    for i in range(16):
        f.wheel(i * 0.1, np.array(step) * i)
        f.scan(i * 0.1, scan(noise=rng))
        assert math.hypot(*f.pose[:2]) < 0.02
        assert abs(f.pose[2]) < 0.02
        flagged |= f.slipping
    assert flagged
    f.wheel(1.6, np.array(step) * 15)
    f.scan(1.6, scan())
    assert not f.slipping
    assert f.pose == f.wheel(1.7, np.array(step) * 15)


def test_lidar_corrects_encoder_bias_while_moving():
    f = Fusion()
    rng = np.random.default_rng(512)
    for i in range(50):
        truth = (0.02 * i, 0.0, 0.0)
        f.wheel(0.1 * i, (0.024 * i, 0.0, 0.0))
        f.scan(0.1 * i, scan(truth, noise=rng))
        assert not f.slipping
    assert math.dist(f.pose, truth) < 0.04


def test_actual_pivot_across_angle_wrap_with_delayed_scan():
    f = Fusion()
    for i in range(41):
        yaw = math.remainder(2.7 + 0.075 * i, math.tau)
        f.wheel(i * 0.1, (0.0, 0.0, yaw))
        if i:
            f.scan(i * 0.1 - 0.05, scan((0.0, 0.0, yaw - 0.0375)))
        assert not f.slipping
        assert math.hypot(*f.pose[:2]) < 0.015
        assert abs(relative(f.pose, (0.0, 0.0, yaw))[2]) < 0.03


def test_unobservable_corridor_and_partial_scan_use_wheels():
    f = Fusion()
    for i in range(30):
        pos = (0.02 * i, 0.0, 0.0)
        f.wheel(i * 0.1, pos)
        pts = scan(pos, corridor=True)
        f.scan(i * 0.1, pts if i < 20 else pts[:100])
        assert f.source == "wheel" and not f.slipping
        assert f.pose == pytest.approx(pos)


def test_no_scan_drift_on_carry_and_no_reset_jump():
    f = Fusion()
    for i in range(20):
        f.wheel(i * 0.1, (2.0, 0.1, 0.2))
        f.scan(i * 0.1, scan((0.04 * i, 0.03 * i, 0.02 * i)))
        assert f.pose == (2.0, 0.1, 0.2) and not f.slipping
    assert f.wheel(2.0, (0.0, 0.0, 0.0)) == (2.0, 0.1, 0.2)
    assert f.wheel(1.9, (8.0, 9.0, 0.0)) == (2.0, 0.1, 0.2)
    f.scan(1.7, scan())
    assert f.pose == (2.0, 0.1, 0.2)


def test_stale_scan_cannot_extend_slip_across_lidar_gap():
    f = Fusion()
    for i in range(5):
        f.wheel(0.1 * i, (0.02 * i, 0.0, 0.0))
        f.scan(0.1 * i, scan())
    assert f.slipping
    for i in range(5, 12):
        f.wheel(0.1 * i, (0.02 * i, 0.0, 0.0))
        f.scan(0.4, scan())
    assert f.source == "wheel" and not f.slipping
    assert f.pose[0] == pytest.approx(0.14, abs=0.005)


@pytest.mark.parametrize("step, trigger, wheel", [
    ((.025, 0., 0.), "linear", "wheel_mm=75.0"),
    ((0., 0., -.08), "angular", "wheel_rad=-0.240"),
    ((.024, 0., .08), "both", "wheel_rad=+0.240"),
])
def test_slip_reports_both_votes_once_per_episode(step, trigger, wheel):
    f = Fusion()
    for start in (0., 2.):  # a sensor gap must rearm the rising edge
        reports = []
        for i in range(7):
            stamp = start + i * .1
            f.wheel(stamp, np.array(step) * i)
            report = f.scan(stamp - .01, scan())
            if report:
                reports.append(report)
                assert f.slipping and f.votes == 2
            assert f.scan(stamp - .01, scan()) is None  # duplicate frame
        assert len(reports) == 1
        first, second = reports[0].split(" -> ")
        assert f"{trigger} scan={start + .29:.3f} window_ms=200" in first
        assert f"{trigger} scan={start + .39:.3f} window_ms=300" in second
        assert wheel in second
        for vote in (first, second):
            assert "lag_ms=10" in vote and "lidar_mm=0.0" in vote
            assert "score=" in vote and "rays=" in vote


def test_turn_slip_is_distinguished_from_a_blocked_forward_drive():
    f = Fusion()
    for i in range(5):
        x = .013 * i
        f.wheel(.1 * i, (x, 0., .05 * i))
        report = f.scan(.1 * i, scan((x, 0., 0.)))
        if i < 4:
            assert report is None and not f.slipping
    assert f.slipping and report.count("angular scan=") == 2
    assert "wheel_mm=52.0 lidar_mm=52.0 wheel_rad=+0.200" in report


def test_unconfirmed_vote_does_not_log_or_cross_a_stopped_interval():
    f = Fusion()
    for i, x in enumerate((0., .025, .05, .05, .075, .10)):
        f.wheel(i * .1, (x, 0., 0.))
        assert f.scan(i * .1, scan()) is None
        assert not f.slipping
    assert f.votes == 1


def test_off_centre_load_can_pivot_the_body_while_wheels_report_straight_travel():
    f = Fusion()
    for i in range(5):
        f.wheel(.1 * i, (.018 * i, 0., 0.))
        # One wheel is unloaded. The axle stays put and the body yaws.
        evidence = f.scan(.1 * i, scan((0., 0., -.035 * i)))
    assert f.slipping and evidence.count("linear scan=") == 2
    assert math.hypot(*f.pose[:2]) < .005
    assert f.pose[2] == pytest.approx(-.14, abs=.005)


@pytest.mark.parametrize("dx,dyaw", [(.018, -.12), (-.018, -.055), (.002, -.055)])
def test_turn_inconsistent_with_forward_scrubbing_is_not_integrated(dx, dyaw):
    f = Fusion()
    for i in range(3):
        f.wheel(.1 * i, (dx * i, 0., 0.))
        assert f.scan(.1 * i, scan((0., 0., dyaw * i))) is None
        assert not f.slipping and f.source == "wheel"
        assert f.pose == pytest.approx((dx * i, 0., 0.))
