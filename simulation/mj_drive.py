"""Offline ESP32 drive approximation for the MuJoCo velocity actuators.

Feed command() the *previous* Physics.advance() result, then send its output
to advance(). Call reset() with each new episode. No transport or hardware.

Timing, signs, filtering, PID and saturation follow src/mcu/src/main.cpp.
The motor curve, lag and breakaway/rolling thresholds are hypotheses, not
identified motor constants. This cannot estimate motor current, torque or
stopping distance on hardware. Tyre slip is modelled by the scene separately.
"""
from collections import deque
import math


HALF_TRACK_MM = 212.94 / 2
MM_PER_TICK = math.pi * 68 / 330


def _wheels(v, w):
    return 1000*v - HALF_TRACK_MM*w, 1000*v + HALF_TRACK_MM*w


def _clip(value, limit):
    return min(limit, max(-limit, value))


class _Wheel:
    def __init__(self):
        self.filtered = self.target = self.integral = self.previous = 0.

    def pid(self, target, measured, dt, kff):
        # computeSpeed() zeros the filter on the first frame with no ticks.
        self.filtered = .8*self.filtered + .2*measured if measured else 0.
        if target != self.target:
            self.integral = self.previous = 0.
            self.target = target
        error = target - self.filtered
        self.integral = _clip(self.integral + dt*error, 100.)
        derivative = (error - self.previous) / dt
        self.previous = error
        return 1.1*error + 1.3*self.integral + .01*derivative + kff*target


class Drive:
    """PWM thresholds in [0,255]. Command latency also delays STOP.

    Inputs and outputs are (m/s, rad/s). Diagnostic attributes pwm and
    filtered hold signed PWM and filtered mm/s, ordered left then right.
    """
    def __init__(self, start_pwm=80, rolling_pwm=15, delay_steps=0, kff=.65):
        if not 0 <= rolling_pwm <= start_pwm <= 255:
            raise ValueError("Expected 0 <= rolling_pwm <= start_pwm <= 255")
        if type(delay_steps) is not int or delay_steps < 0:
            raise ValueError("Expected a nonnegative integer delay_steps")
        if not math.isfinite(kff) or kff < 0:
            raise ValueError("Expected finite nonnegative kff")
        self.start_pwm, self.rolling_pwm = start_pwm, rolling_pwm
        self.delay_steps, self.kff = delay_steps, kff
        self.reset()

    def reset(self):
        self._queue = deque()
        self._stop()

    def _stop(self):
        self._motors = (_Wheel(), _Wheel())
        self._straight = False
        self._tick_diff = 0.
        self.pwm = (0, 0)
        self.filtered = (0., 0.)

    def _motor(self, pwm, measured, dt):
        # A previous command alone is not evidence that the shaft moved.
        # Brake to rest before applying breakaway torque in the other direction.
        if pwm * measured < 0 or (not measured and abs(pwm) < self.start_pwm):
            return 0.
        # Approximate steady-state motor slope, independent of controller Kff.
        # First-order response is interpolated from actual wheel feedback.
        speed = min(500., max(0., abs(pwm) - self.rolling_pwm) / .65)
        demand = math.copysign(speed, pwm)
        return _clip(measured + (demand - measured) * -math.expm1(-dt/.08), 500.)

    def command(self, v, w, feedback, dt=.05):
        fv, fw = feedback
        if not all(map(math.isfinite, (v, w, fv, fw, dt))) or dt <= 0:
            raise ValueError("Expected a finite command, feedback and positive dt")
        self._queue.append((v, w))
        if len(self._queue) <= self.delay_steps:
            return 0., 0.
        v, w = self._queue.popleft()
        if abs(v) < .01 and abs(w) < .1:
            self._stop()
            return 0., 0.

        measured = _wheels(fv, fw)
        # Undo floating-point round-off when one encoder reported zero.
        measured = tuple(0. if abs(m) < 1e-8 else m for m in measured)
        targets = _wheels(v, w)
        left, right = (motor.pid(target, actual, dt, self.kff)
                       for motor, target, actual in zip(self._motors, targets, measured))
        self.filtered = tuple(motor.filtered for motor in self._motors)
        if self._straight:
            self._tick_diff += (measured[0] - measured[1]) * dt / MM_PER_TICK
        self._straight = abs(w) < .0001
        if not self._straight:
            self._tick_diff = 0.
        elif min(map(abs, targets)) > 1:
            correction = _clip(3*self._tick_diff, 40.) / 2
            left -= correction
            right += correction
        self.pwm = (int(_clip(left, 255)), int(_clip(right, 255)))
        ls, rs = (self._motor(p, m, dt) for p, m in zip(self.pwm, measured))
        return (ls + rs)/2000, (rs - ls)/(2*HALF_TRACK_MM)
