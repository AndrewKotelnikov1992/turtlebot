"""Offline motor model checks with optional closed-loop MuJoCo replay."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_drive import Drive


ZERO = (0., 0.)


def test_stuck_start_pid_accumulation_and_change_of_setpoint():
    d = Drive(130, 15)
    for frame in range(20):
        assert d.command(-.04, 0., ZERO) == ZERO
        if not frame:
            assert d.pwm == (-80, -80)
    assert d.pwm == (-122, -122)
    assert d.command(-.035, 0., ZERO) == ZERO
    assert d.pwm == (-70, -70)  # Integral and previous error reset.
    # A stationary shaft can eventually overcome breakaway if still commanded.
    assert any(d.command(-.035, 0., ZERO)[0] < 0 for _ in range(35))
    stock = Drive(130, 15, kff=.25)
    stock.command(-.04, 0., ZERO)
    assert stock.pwm == (-64, -64)


def test_feedback_allows_slow_rolling_until_stop_or_reversal():
    d = Drive(130, 15)
    assert d.command(-.035, 0., ZERO) == ZERO
    assert d.command(-.065, 0., ZERO)[0] < 0
    for expected in (-6., -10.8):
        assert d.command(-.035, 0., (-.03, 0.))[0] < 0
        assert d.filtered == pytest.approx((expected, expected))
        assert d.rolling_pwm < -d.pwm[0] < d.start_pwm
    assert d.command(-.035, 0., ZERO) == ZERO
    assert d.filtered == ZERO
    assert d.command(.04, 0., (-.04, 0.)) == ZERO  # brake
    assert d.command(.04, 0., ZERO) == ZERO  # needs breakaway again
    assert d.command(.08, 0., ZERO)[0] > 0


def test_stop_delay_and_reset_clear_motor_state():
    d = Drive(20, 10, delay_steps=2)
    assert d.command(.1, 0., ZERO) == ZERO
    assert d.command(.1, 0., ZERO) == ZERO
    assert d.command(0., 0., ZERO)[0] > 0
    assert d.command(0., 0., ZERO)[0] > 0
    assert d.command(.1, 0., (.05, 0.)) == ZERO
    assert d.filtered == d.pwm == ZERO
    d.reset()
    assert all(d.command(0., 0., ZERO) == ZERO for _ in range(4))


def test_deadband_turn_saturation_and_independent_wheel_correction():
    d = Drive(0, 0)
    assert d.command(.009, -.099, ZERO) == ZERO
    assert d.command(.01, 0., ZERO)[0] > 0
    d.reset()
    v, w = d.command(0., -1.5, ZERO)
    assert v == 0 and w < 0 and d.pwm == (255, -255)
    d.reset()
    d.command(.08, 0., ZERO)
    d.command(.08, 0., (.04, -.12))
    assert d.filtered[0] > d.filtered[1]
    assert 0 < d.pwm[0] < d.pwm[1]


@pytest.mark.parametrize("config", [
    dict(start_pwm=256), dict(start_pwm=30, rolling_pwm=31),
    dict(rolling_pwm=-1), dict(kff=float("nan")), dict(delay_steps=-1),
    dict(delay_steps=1.5),
])
def test_bad_drive_settings(config):
    with pytest.raises(ValueError):
        Drive(**config)


def test_closed_loop_from_rest_with_actual_quantized_encoders():
    pytest.importorskip("mujoco")
    import numpy as np
    from mj_scene import Physics
    from robot_bringup.floor import Floor
    from robot_bringup.motion import limited

    sim = Physics(Floor(np.zeros((100, 100), np.int8), .04, [-2., -2.], []))

    def replay(threshold, targets):
        sim.reset((0., 0., 0.))
        d = Drive(threshold, 15)
        cmd = feedback = ZERO
        travel = []
        for target in targets:
            cmd = limited(cmd, (target, 0.), .05)
            feedback = sim.advance(*d.command(*cmd, feedback))
            travel.append(-sim.pose[0])
        assert not sim.contacts
        return travel

    assert max(map(abs, replay(130, [-.04]*20))) < .0001
    assert .025 < replay(80, [-.04]*20)[-1] < .05
    boosted = replay(130, [-.065]*6 + [-.035]*14)
    assert boosted[-1] - boosted[5] > .01
