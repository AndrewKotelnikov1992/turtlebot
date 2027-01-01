"""Planar odometry in the axle frame. No ROS or map dependency.

A wheel prediction is available at every packet. Register scans against a
short-lived *fixed* keyframe so that slow slip is observable above lidar noise.
Only correct the motion over the measured interval, then reapply any wheel
travel since the scan. A carry is a discontinuity for the map localizer, not
a reason to move the local odom frame by metres.
"""

import math
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from .motion import HALF_TRACK, coverage


def compose(p, d):
    c, s = math.cos(p[2]), math.sin(p[2])
    return (
        p[0] + c * d[0] - s * d[1],
        p[1] + s * d[0] + c * d[1],
        math.remainder(p[2] + d[2], math.tau),
    )


def relative(p, q):
    c, s = math.cos(p[2]), math.sin(p[2])
    dx, dy = q[0] - p[0], q[1] - p[1]
    return (c * dx + s * dy, c * dy - s * dx, math.remainder(q[2] - p[2], math.tau))


class Reference:
    """Robust point-to-line ICP. Reject unobservable directions and poor fits."""

    def __init__(self, pts):
        # Ordered rays. Avoid normals across depth edges, missing sectors and corners.
        span = 1 if len(pts) < 225 else 2
        a = pts - np.roll(pts, span, axis=0)
        b = np.roll(pts, -span, axis=0) - pts
        al, bl = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        good = (
            (np.sum(a * b, axis=1) > 0.72 * al * bl)
            & (al > 0.008)
            & (bl > 0.008)
            & (al < 0.30)
            & (bl < 0.30)
        )
        self.pts = pts[good]
        self.tree = cKDTree(self.pts)
        tangent = (a + b)[good]
        self.normals = (
            tangent[:, ::-1] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
        )

    def fit(self, pts, guess):
        if len(self.pts) < 45:
            return None
        x, y, yaw = guess
        for i in range(7):
            c, s = math.cos(yaw), math.sin(yaw)
            q = pts @ np.array([[c, s], [-s, c]])
            p = q + (x, y)
            dist, idx = self.tree.query(p, distance_upper_bound=0.18 if i < 2 else 0.11)
            mask = dist < np.inf
            if mask.sum() < max(45, 0.45 * len(p)):
                return None
            k = idx[mask]
            n = self.normals[k]
            residual = np.sum((self.pts[k] - p[mask]) * n, axis=1)
            w = 1 / (1 + (residual / (0.04 if i < 2 else 0.022)) ** 2)
            j = np.column_stack((n, np.sum(q[mask][:, ::-1] * [-1, 1] * n, axis=1)))
            jt = j.T * w
            h = jt @ j
            # A straight corridor may have hundreds of perfect matches and
            # still tell us nothing about travel along the corridor.
            if np.linalg.eigvalsh(h)[0] < 0.035 * len(p):
                return None
            step = np.linalg.solve(h, jt @ residual)
            x, y, yaw = (x, y, yaw) + step
            if np.max(np.abs(step)) < 0.0004 or i == 6:
                score = np.sum(1 / (1 + (residual / 0.025) ** 2)) / len(p)
                if score >= 0.57 and np.max(np.abs(step)) < 0.004:
                    return np.array([x, y, yaw]), score
                return None


class Fusion:
    def __init__(self):
        self.history = deque(maxlen=32)
        self.pose = self.anchor = None
        self.last_scan = -math.inf
        self.last_raw = None
        self.source = "wheel"
        self.slipping = False
        self.votes = 0
        self._first_vote = None

    def wheel(self, t, p):
        p = tuple(p)
        if self.history and t <= self.history[-1][0]:
            return self.pose
        if not self.history:
            self.pose = p
        else:
            stamp, prev = self.history[-1]
            d = relative(prev, p)
            dt = t - stamp
            if (
                dt > 0.4
                or math.hypot(*d[:2]) > 0.6 * dt + 0.045
                or abs(d[2]) > 1.8 * dt + 0.1
            ):
                # UART reset or pose rebase. Never turn a counter jump into travel.
                self.history.clear()
                self._reset()
            else:
                self.pose = compose(self.pose, d)
        self.history.append((t, p))
        if t - self.last_scan > 0.4:
            self._reset()
        return self.pose

    def _reset(self):
        self.anchor = self.last_raw = None
        self.source = "wheel"
        self.slipping = False
        self.votes = 0
        self._first_vote = None

    def _at(self, t):
        if not self.history or t < self.history[0][0] or t > self.history[-1][0]:
            return None
        end, q = self.history[-1]
        for start, p in reversed(self.history):
            if start == t:
                return p
            if start < t:
                return compose(
                    p, np.array(relative(p, q)) * ((t - start) / (end - start))
                )
            end, q = start, p

    def scan(self, t, pts):
        """Return diagnostic evidence once, on a rising slip indication."""
        if t <= self.last_scan or not math.isfinite(t):
            return
        raw = self._at(t)
        if raw is None or self.history[-1][0] - t > 0.25:
            return
        self.last_scan = t
        pts = pts[np.isfinite(pts).all(axis=1)]
        if not coverage(pts):
            self._reset()
            return
        tail = relative(raw, self.history[-1][1])
        at_scan = compose(self.pose, relative(self.history[-1][1], raw))
        # Repeated packets at rest must not cause another ICP correction or
        # count as a second slip observation when wheel travel has stopped.
        if self.last_raw == raw:
            self._reset()
        self.last_raw = raw
        if self.anchor is not None:
            start, prev, base, ref = self.anchor
            delta = np.array(relative(prev, raw))
            dist, turn = math.hypot(*delta[:2]), abs(delta[2])
            if t - start <= 0.85 and (dist >= 0.0002 or turn >= 0.0005):
                correction = self._correct(ref, pts, delta, dist, turn)
                if correction is not None:
                    d, evidence = correction
                    at_scan = compose(base, d)
                    self.pose = compose(at_scan, tail)
                    if t - start < 0.75 and (
                        self.votes or (dist < 0.10 and turn < 0.20)
                    ):
                        return evidence
                    self.anchor = (t, raw, at_scan, Reference(pts))
                    return evidence
            self._reset()
            self.last_raw = raw
        self.anchor = (t, raw, at_scan, Reference(pts))

    def _correct(self, ref, pts, delta, dist, turn):
        """Try both the no-slip and stationary hypotheses, in the same frame."""
        result = ref.fit(pts, delta)
        if turn > 0.035 or dist > 0.025:
            still = ref.fit(pts, (0.0, 0.0, 0.0))
            if still and (not result or still[1] > result[1] + 0.015):
                result = still
        if not result:
            return None
        lidar, score = result
        shift = math.hypot(*lidar[:2])
        position_error = math.dist(lidar[:2], delta[:2])
        angle_error = abs(lidar[2] - delta[2])
        # A low off-centre obstruction can pivot the body while both wheels
        # report straight travel. Bound this by wheel travel and track width.
        # Require a well-observed, nearly stationary axle. Keep the usual
        # rotation gate for a carry, ambiguous scan or commanded turn.
        scrub = (score >= .70 and delta[0] >= .012 and turn < .035
                 and shift < .28 * dist and abs(lidar[2]) <= min(.17, dist / (2 * HALF_TRACK)))
        # Do not follow a jump to another wall or a large hand displacement.
        if (
            shift > dist * 1.35 + 0.025
            or (not scrub and abs(lidar[2]) > turn * 1.4 + 0.045)
            or position_error > dist + 0.03
            or (not scrub and angle_error > turn + 0.08)
        ):
            return None
        linear = dist >= 0.045 and shift < 0.28 * dist
        angular = turn >= 0.135 and abs(lidar[2]) < 0.28 * turn
        spin = score >= 0.64 and (linear or angular)
        self.votes = self.votes + 1 if spin else 0
        self.slipping = self.votes >= 2
        evidence = None
        if self.votes in (1, 2):
            # Keep both observations. They may share a keyframe or disagree
            # on whether translation or rotation caused the slip indication.
            trigger = "both" if linear and angular else "linear" if linear else "angular"
            vote = (
                f"{trigger} scan={self.last_scan:.3f} "
                f"window_ms={1000 * (self.last_scan - self.anchor[0]):.0f} "
                f"lag_ms={1000 * (self.history[-1][0] - self.last_scan):.0f} "
                f"wheel_mm={dist * 1000:.1f} lidar_mm={shift * 1000:.1f} "
                f"wheel_rad={delta[2]:+.3f} lidar_rad={lidar[2]:+.3f} "
                f"score={score:.3f} rays={len(pts)}"
            )
            if self.votes == 1:
                self._first_vote = vote
            else:
                evidence = f"Odometry slip: {self._first_vote} -> {vote}"
        # Drop the wheel prior on a clear discrepancy, even before declaring slip.
        agree = position_error < 0.014 and angle_error < 0.025
        self.source = "blend" if agree else "lidar"
        return (0.75 * lidar + 0.25 * delta if agree else lidar), evidence
