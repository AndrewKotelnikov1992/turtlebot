import math

import numpy as np
from robot_bringup.scan_guard import ScanGuard


def room():
    # Rectangular room, offset from the robot to make rotations observable.
    x = np.arange(-2, 3, 0.04)
    y = np.arange(-1, 2, 0.04)
    return np.vstack(
        [np.column_stack((x, np.full_like(x, v))) for v in (-1, 2)]
        + [np.column_stack((np.full_like(y, v), y)) for v in (-2, 3)]
    )


def test_carry_and_return():
    guard = ScanGuard()
    scan = room()
    origin = (0, 0, 0)
    assert guard.accept(scan, origin)
    # Even slow moves must not teach the filter the displaced position.
    for offset in np.arange(0.01, 0.8, 0.01):
        accepted = guard.accept(scan - offset, origin)
        if offset > 0.30:
            assert not accepted
    assert guard.lost
    for _ in range(4):
        assert not guard.accept(scan, origin)
    assert guard.lost
    assert guard.accept(scan, origin)
    assert not guard.lost


def test_normal_travel_rotation_and_occlusion():
    guard = ScanGuard()
    scan = room()
    for x in np.arange(0, 1, 0.02):
        a = 4 * x
        c, s = math.cos(a), math.sin(a)
        points = (scan - [x, 0]) @ np.array([[c, -s], [s, c]])
        points[:50] *= 0.4
        assert guard.accept(points, (x, 0, math.remainder(a, math.tau)))
    assert not guard.lost


def test_isolated_outliers_are_not_forwarded():
    guard = ScanGuard()
    scan = room()
    pose = (0, 0, 0)
    for _ in range(5):
        assert guard.accept(scan, pose)
        assert not guard.accept(scan @ np.array([[0, 1], [-1, 0]]), pose)
        assert not guard.lost


def test_pivot_slip_freezes_draft_without_a_carry():
    scan = room()
    guard = ScanGuard()
    # Wheel yaw changes gradually enough to fool the short carry reference.
    for i in range(10):
        accepted = guard.accept(scan, (0, 0, -.07*i), drive_stamp=.1*i)
        if i >= 5:
            assert not accepted
        if guard.lost:
            break
    assert guard.lost and guard.slipping
    assert i <= 7


def test_normal_pivot_and_paused_command_do_not_trigger_slip():
    scan = room()
    guard = ScanGuard()
    for i in range(50):
        a = i * .08
        c, s = math.cos(a), math.sin(a)
        points = scan @ np.array([[c, -s], [s, c]])
        assert guard.accept(points, (0, 0, a), drive_stamp=i*.1 if i != 12 else None)
    assert not guard.slipping and not guard.lost
