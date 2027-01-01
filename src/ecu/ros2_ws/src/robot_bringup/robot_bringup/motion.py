"""Small, deterministic motion limits shared by manual and autonomous driving."""

import math
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

ZERO = (0.0, 0.0)
MAX_LINEAR = 0.5
MAX_TURN = 1.6
# Largest supported half-track in metres, including custom geometry.
HALF_TRACK = 0.120


LIDAR_X = -0.0331  # ldlidar_base relative to the drive axle, metres


def offset_pose(pose, distance):
    x, y, yaw = pose
    return [x + distance * math.cos(yaw), y + distance * math.sin(yaw), yaw]


def project(ranges, start, inc):
    r = np.asarray(ranges)
    a = start + np.arange(len(r)) * inc
    good = np.isfinite(r) & (r >= 0.03) & (r <= 15.0)
    return np.column_stack(
        (r[good] * np.cos(a[good]) + LIDAR_X, r[good] * np.sin(a[good]))
    )


def coverage(points):
    """Reject partial scans even if the remaining sector has many returns."""
    if len(points) < 80:
        return False
    angles = np.sort(np.arctan2(points[:, 1], points[:, 0] + 0.0331))
    gaps = np.diff(angles, append=angles[0] + math.tau)
    return bool(gaps.max() < math.pi / 3)


def dock(points):
    """Match the central face and both chamfers, in the rear sector only.
    Returns a geometric observation, never confirmation of charging.
    """
    u, v = -points[:, 0], points[:, 1]
    near = (u > 0.15) & (u < 0.65) & (np.abs(v) < 0.14)
    if near.sum() < 10:
        return None
    d = u[near].min()
    face = near & (u < d + 0.012)
    if face.sum() < 5:
        return None
    center = (v[face].max() + v[face].min()) / 2
    if abs(center) > 0.045 or np.ptp(v[face]) < 0.036:
        return None
    for side in (-1, 1):
        across = side * (v - center)
        wing = (
            near & (across > 0.05) & (across < 0.09) & (u > d + 0.012) & (u < d + 0.062)
        )
        if wing.sum() < 2:
            return None
    return {"range_m": round(float(d), 3), "offset_m": round(float(center), 3)}


def limited(previous, target, dt, *, manual=False):
    if not all(map(math.isfinite, target)):
        raise ValueError("Скорость")
    if target == ZERO:
        return ZERO
    dt = min(0.08, max(0.0, dt))

    def step(v, t, limit, acc):
        return max(-limit, min(limit, v + max(-acc * dt, min(acc * dt, t - v))))

    if manual:
        # Limit the faster wheel, even when changing from full turn to straight.
        v = max(-MAX_LINEAR, min(MAX_LINEAR, target[0]))
        w = max(-MAX_TURN, min(MAX_TURN, target[1]))
        scale = max(1.0, (abs(v) + HALF_TRACK * abs(w)) / MAX_LINEAR)
        v, w = v / scale, w / scale
        # Interpolating a common fraction keeps both wheel speeds in bounds.
        fraction = max(abs(v - previous[0]) / 0.65, abs(w - previous[1]) / 2.4)
        if fraction <= dt:
            return float(v), float(w)
        return (
            previous[0] + (v - previous[0]) * dt / fraction,
            previous[1] + (w - previous[1]) * dt / fraction,
        )
    # Only in-place Nav2 spins need the extra wheel torque. Decelerate to
    # the curved-motion limit before adding translation after a fast spin.
    if not target[0] and not previous[0]:
        return 0.0, step(previous[1], target[1], 1.5, 2.4)
    if abs(previous[1]) > 0.70:
        return 0.0, step(previous[1], max(-0.7, min(0.7, target[1])), 1.5, 2.4)
    return step(previous[0], target[0], 0.18, 0.35), step(
        previous[1], target[1], 0.70, 1.4
    )


def blocked(points, v, w):
    if not v and not w:
        return False
    if len(points) < 40:
        return True
    x, y = points.T
    # Straight departure can clear a dock immediately behind the chassis.
    if abs(w) < 0.001:
        return bool(
            np.any(
                (np.abs(y) < 0.165)
                & (
                    (x > 0) & (x < 0.14 + 0.55 * v)
                    if v > 0
                    else (x < 0) & (x > -0.32 + 0.55 * v)
                )
            )
        )
    # Swept footprint about the drive axle, including the rear power switch.
    for t in (0.0, 0.15, 0.3, 0.45, 0.6):
        a = w * t
        c, s = math.cos(a), math.sin(a)
        dx, dy = x - v * s / w, y - v * (1 - c) / w
        ahead, side = dx * c + dy * s, -dx * s + dy * c
        if np.any((ahead > -0.27) & (ahead < 0.105) & (np.abs(side) < 0.16)):
            return True
    return False


def can_end_departure(travel, points, observation):
    """Stop advancing early only after clearing the actual dock and its corners."""
    return bool(
        travel >= 0.12
        and observation
        and observation["range_m"] >= 0.34
        and coverage(points)
        and any(not blocked(points, 0, w) for w in (-1.32, 1.32))
    )


def passing_dock_support(travel, points, floor, pose):
    """Keep the rear corners clear of a visible side support at departure.

    Only extend a straight exploration exit through observed free space.
    The normal collision, freshness, progress and time guards still apply.
    """
    if not .20 <= travel < .58 or not coverage(points):
        return False
    x, y = points.T
    side = np.abs(y)
    if not np.any((x > -.265) & (x < .16) & (side >= .17) & (side < .25)):
        return False
    if np.any((x > -.22) & (x < .30) & (side < .17)):
        return False
    return ClearanceStep.clear(floor, pose, points, .18)


class SurveyTurn:
    """One short, stationary change of viewpoint before retrying exploration."""

    rate = 1.32

    def __init__(self, now, odom, direction, *, angle=.50, speed=None):
        self.start = tuple(odom)
        self.since = now
        self.direction = direction
        self.angle = angle
        self.speed = self.rate if speed is None else speed

    @classmethod
    def full_sweep(cls, points, direction, *, angle=.50, speed=None):
        # The forward-looking stop check runs throughout the 0.5 rad survey.
        # Rank the two sides over that whole horizon before starting.
        limit = angle + .6 * (cls.rate if speed is None else speed)
        angles = np.linspace(0., direction * limit, max(28, math.ceil(limit/.04)+1))[:, None]
        c, s = np.cos(angles), np.sin(angles)
        x, y = points.T
        along, side = x*c + y*s, y*c - x*s
        return not np.any((along > -.27) & (along < .105) & (np.abs(side) < .16))

    @classmethod
    def escape(cls, now, odom, floor, pose, points, choices):
        """Prefer the shortest safe pivot that actually opens a way forward.

        Rotate hits about the axle, not the offset laser. This only authorizes
        rotation. Nav2 must plan any translation from fresh scans afterwards.
        """
        if not coverage(points) or not floor.allowed(pose):
            return None
        speed = .65
        x, y, yaw = pose
        for angle in (.50, .90, 1.10):
            exits = []
            for side in choices:
                if side not in (-1, 1) or not cls.full_sweep(
                    points, side, angle=angle, speed=speed
                ):
                    continue
                clearance = math.inf
                for delta in (-.05, 0., .05):
                    a = side * (angle + delta)
                    c, s = math.cos(a), math.sin(a)
                    ahead, across = points @ [c, s], points @ [-s, c]
                    corridor = ahead[(ahead > 0) & (np.abs(across) < .165)]
                    if (not len(corridor) or corridor.min() < .28
                            or not floor.forward_free((x, y, yaw+a), .14)):
                        break
                    clearance = min(clearance, corridor.min())
                else:
                    exits.append((clearance, side))
            if exits:
                return cls(now, odom, max(exits)[1], angle=angle, speed=speed)
        return None

    @classmethod
    def choose(cls, now, odom, points, preferred=1):
        possible = [d for d in (preferred, -preferred)
                    if not blocked(points, 0, d * cls.rate)]
        if not possible:
            return None
        direction = next((d for d in possible if cls.full_sweep(points, d)), possible[0])
        return cls(now, odom, direction)

    def command(self, now, odom):
        yaw = self.direction * math.remainder(odom[2] - self.start[2], math.tau)
        if (
            now - self.since > 3
            or math.dist(odom[:2], self.start[:2]) > 0.06
            or yaw < -0.10
        ):
            raise ValueError("Не удалось повернуться для повторного сканирования")
        if yaw >= self.angle:
            return ZERO
        return 0.0, self.direction * self.speed


class Progress:
    """Compare sustained drive demand, travel estimate and wheel speed."""

    def __init__(self):
        self.sample = None
        self.advance = None

    def stalled(self, now, cmd, pose, speed):
        v, w = cmd
        # A spinning wheel repeatedly moves the odom prediction forward and
        # SLAM snaps it back. Yaw changes and these small jumps must not keep
        # resetting the watchdog while the chassis is pushing into an object.
        if v < 0.03:
            self.advance = None
        elif not self.advance or math.dist(pose[:2], self.advance[1]) >= 0.105:
            self.advance = (now, tuple(pose[:2]))
        elif now - self.advance[0] > 4.0:
            return True
        if abs(v) < 0.03 and abs(w) < 0.12:
            self.sample = None
            return False
        # A pivot cannot consume the time needed to start rolling.
        phase = 1 if v >= 0.03 else -1 if v <= -0.03 else 0
        if not self.sample or self.sample[2] != phase:
            self.sample = (now, pose, phase)
            return False
        since, base, _ = self.sample
        dyaw = math.remainder(pose[2] - base[2], math.tau)
        if math.dist(pose[:2], base[:2]) > 0.035 or abs(dyaw) > 0.14:
            self.sample = (now, pose, phase)
            return False
        moving = abs(speed[0]) > 0.01 or abs(speed[1]) > 0.05
        return now - since > (2.0 if moving else 0.9)


class RearView:
    """Fill intermittent ray gaps from recent, odometry-aligned LD19 returns."""

    def __init__(self):
        self.scans = deque(maxlen=6)

    def add(self, stamp, pose, points):
        if self.scans and stamp <= self.scans[-1][0]:
            self.scans.clear()
        self.scans.append((stamp, tuple(pose), points))

    def status(self, now, distance):
        """True for a clear corridor, False for a hit, None for missing rays."""
        if not self.scans:
            return None
        stamp, pose, latest = self.scans[-1]
        if not 0 <= now - stamp <= 0.30 or not coverage(latest):
            return None
        if rear_hit(latest, distance):
            return False
        # A large new blind sector cannot be bridged with older measurements.
        if not rear_clear(latest, distance, max_gap=0.32):
            return None
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        scans = [latest]
        for when, (px, py, angle), points in reversed(list(self.scans)[:-1]):
            theta = math.remainder(angle - yaw, math.tau)
            dx, dy = px - x, py - y
            if now - when > 0.32 or math.hypot(dx, dy) > 0.04 or abs(theta) > 0.08:
                break
            ca, sa = math.cos(theta), math.sin(theta)
            scans.append(points @ np.array([[ca, sa], [-sa, ca]]) +
                         [dx * c + dy * s, -dx * s + dy * c])
        # Preserve every hit, including an obstacle seen only in the latest scan.
        merged = np.vstack(scans)
        if rear_hit(merged, distance):
            return False
        return True if rear_clear(merged, distance) else None


def rear_hit(points, distance):
    x, y = points.T
    return bool(np.any((x < 0) & (x > -(0.32 + distance)) & (np.abs(y) < 0.18)))


def rear_clear(points, distance, *, max_gap=0.16):
    """Require consecutive rear returns as well as a clear braking corridor."""
    if len(points) < 40 or rear_hit(points, distance):
        return False
    x, y = points.T
    angles = np.arctan2(y, -x - 0.0331)
    rear = np.sort(angles[np.abs(angles) < 1.05])
    return bool(
        len(rear) >= 20 and np.diff(rear, prepend=-1.05, append=1.05).max() < max_gap
    )


def initial_turn(pose, plan):
    x, y, yaw = pose
    for px, py in plan:
        if math.hypot(px - x, py - y) >= 0.30:
            return math.remainder(math.atan2(py - y, px - x) - yaw, math.tau)
    return 0.0


def turnaround(points, pose, plan):
    """Select a safe side for a U-turn after reversing, using the old path as a hint."""
    angle = initial_turn(pose, plan)
    if abs(angle) < math.radians(135) or not coverage(points):
        return 0

    # Check both complete sweeps with the same margins used by blocked().
    # Nav2 still collision-checks the actual pivot and all subsequent motion.
    best, direction = -1.0, 0
    for sweep in (angle, angle - math.copysign(math.tau, angle)):
        clearance = math.inf
        for t in np.linspace(0, sweep, math.ceil(abs(sweep) / 0.05) + 1):
            c, s = math.cos(t), math.sin(t)
            forward = points[:, 0] * c + points[:, 1] * s
            side = -points[:, 0] * s + points[:, 1] * c
            gap = np.maximum(np.maximum(-0.27 - forward, forward - 0.105), np.abs(side) - 0.16)
            clearance = min(clearance, float(gap.min()))
            if clearance <= 0:
                break
        # Prefer the shorter sweep when clearances differ only by lidar noise.
        if clearance > 0 and clearance > best + 0.01:
            best, direction = clearance, 1 if sweep > 0 else -1
    return direction


class TripStart:
    """Evidence that Nav2 repeatedly projected a pivot but never began driving."""

    def __init__(self, now, odom):
        self.since = now
        self.origin = tuple(odom)
        self.count = 0
        self.last = None

    def observe(self, now, xy):
        # A pure rotation projects the same odom XY for every footprint check.
        if not xy or any(math.dist(p, self.origin[:2]) > 0.015 for p in xy):
            self.count = 0
            return
        self.last = now
        self.count += 1

    def blocked(self, now, odom):
        return (
            self.count >= 2
            and now - self.last < 0.35
            and now - self.since <= 2.0
            and math.dist(odom[:2], self.origin[:2]) < 0.015
            and abs(math.remainder(odom[2] - self.origin[2], math.tau)) < 0.05
        )


class Retreat:
    """One bounded attempt to back straight out of a blocked approach."""

    distance = 0.12  # reserve the whole corridor, including braking room
    release = 0.10  # enough space to replan without creeping the last 2 cm
    speed = 0.10

    def __init__(self, now, pose, goal, result, *, trip_path=None, contact=False, visible=False):
        self.contact = contact
        self.visible = visible and not contact and trip_path is None
        self.trip_path = trip_path
        self.since = now
        self.goal = goal
        self.result = result
        self.start = None
        self.start_scan = None
        self.wait_scan = None
        self.progress = Progress()
        x, y, a = pose
        offset = .17 if contact else .31
        self.patch = (x + offset * math.cos(a), y + offset * math.sin(a))

    def short_release(self, floor, pose, points, choices, clear):
        """Try a shorter reverse only if it can unlock a guarded exit turn."""
        if not self.visible or not coverage(points):
            return False
        for back, reserved in ((.03, .042), (.05, .062)):
            if not clear(reserved):
                return False
            future = offset_pose(pose, -back)
            if SurveyTurn.escape(0., future, floor, future, points + [back, 0.], choices):
                self.release, self.distance, self.speed = back, reserved, .04
                return True
        return False

    def select_distance(self, known, clear):
        """Select once, while stopped. Never shorten the corridor in motion."""
        status = clear(self.distance)
        if status:
            self.retrace(known, clear)
            return True
        if status is None or not self.contact:
            return False
        # The low dock shelf can be invisible to the lidar. Only back along
        # the actual approach and reserve a further 12 mm for stopping.
        for mm in range(95, 29, -5):
            release = mm / 1000
            distance = (mm + 12) / 1000
            if known >= release and clear(distance):
                self.release, self.distance, self.speed = release, distance, .04
                return True
        return False

    def command_speed(self, remaining):
        # Match blocked()'s 0.55 s lookahead, including near the release point.
        return min(self.speed, remaining / .55)

    @staticmethod
    def after_contact(points, choices):
        """After a verified release: replan (0), survey (+/-1), or hold (None).

        Include the virtual contact in points. A normal approach can still be
        blocked even if the robot could creep a few millimetres straight on.
        """
        if not coverage(points):
            return None
        if not blocked(points, .18, 0):
            return 0
        for side in choices:
            if side in (-1, 1) and SurveyTurn.full_sweep(points, side):
                return side
        return None if blocked(points, .01, 0) else 0

    def retrace(self, known, clear):
        """Give the rear corners room to swing after a low frontal contact."""
        if not self.contact:
            return
        # A rear corner sweeps farther than the side of the chassis. Losing
        # 5 cm to rounding down to 22 cm can close both sides of the detour.
        for distance in (.28, .27, .26, .25, .24, .22, .16):
            if known >= distance and clear(distance + .02):
                self.distance, self.release = distance + .02, distance
                return

    def scan_confirms_reverse(self, points):
        """Compare a settled scan with the one before reverse in the axle frame."""
        if self.start_scan is None or not coverage(points):
            return False
        if self.release < .10:
            # The normal 35 mm hit tolerance can cover the *whole* movement.
            # Require observable, consistent translation, even if odom advanced.
            from .fusion import Reference

            if not coverage(self.start_scan):
                return False
            fit = Reference(self.start_scan).fit(points, (0., 0., 0.))
            if fit is None:
                return False
            (dx, dy, yaw), score = fit
            return bool(score >= .64 and self.release - .006 <= -dx <= self.distance + .006
                        and abs(dy) <= .012 and abs(yaw) <= .06)
        reference = cKDTree(self.start_scan)

        # Compare backward travel against standing still, allowing small yaw
        # drift for both hypotheses. Parallel walls alone are inconclusive.
        def score(distance):
            best = 0.0
            for angle in (-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12):
                c, s = math.cos(angle), math.sin(angle)
                aligned = points @ np.array([[c, s], [-s, c]]) - [distance, 0]
                error = reference.query(aligned, distance_upper_bound=0.1)[0]
                best = max(best, float(np.mean(error < 0.035)))
            return best

        moved = max(score(self.release + d) for d in (-0.03, 0.0, 0.03, 0.06))
        return moved >= 0.55 and moved > score(0.0) + 0.08

    def remaining(self, now, odom):
        x, y, a = self.start
        dx, dy = odom[0] - x, odom[1] - y
        travel = -dx * math.cos(a) - dy * math.sin(a)
        compact = self.release < .10
        if (
            abs(math.remainder(odom[2] - a, math.tau)) > (.06 if compact else .12)
            or abs(dx * math.sin(a) - dy * math.cos(a)) > (.012 if compact else .025)
            or travel < (-.006 if compact else -.015)
        ):
            raise ValueError("Откат остановлен. Робот отклонился от прямой")
        if travel < self.release and now - self.since > 1.8 + self.release / self.speed:
            raise ValueError(
                f"Время отката истекло. Пройдено {max(0, travel) * 100:.1f} см"
            )
        return max(0.0, self.distance - travel)

    def complete(self, remaining):
        return remaining <= self.distance - self.release + 1e-6


class Reserve:
    """One explicit, non-persistent authorization to return to a staging pose."""

    def __init__(self):
        self.target = None
        self.since = None

    def due(self, now, voltage):
        if self.target is None or voltage > 14.4:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= 8.0


class ClearanceStep:
    """A single straight, forward nudge when the rear corner prevents a pivot."""
    speed = .06

    def __init__(self, now, odom, distance, direction):
        self.since = now
        self.start = tuple(odom)
        self.distance = distance
        self.direction = direction

    @staticmethod
    def clear(floor, pose, points, distance):
        if not coverage(points) or not floor.allowed(pose):
            return False
        # Require consecutive frontal rays, including between the two corners.
        angles = np.arctan2(points[:, 1], points[:, 0] - LIDAR_X)
        sector = np.sort(angles[np.abs(angles) < 1.15])
        if len(sector) < 20 or np.diff(sector, prepend=-1.15, append=1.15).max() > .14:
            return False
        x, y = points.T
        if np.any((x > 0) & (x < .14 + distance + .02) & (np.abs(y) < .165)):
            return False
        return floor.forward_free(pose, distance + .02)

    @classmethod
    def choose(cls, now, odom, floor, pose, points, preferred):
        if not coverage(points) or any(
            not blocked(points, 0, d * SurveyTurn.rate) for d in (1, -1)
        ):
            return None
        fallback = None
        for distance in (.03, .05, .08):
            if not cls.clear(floor, pose, points, distance):
                break
            for direction in (preferred, -preferred):
                if all(not blocked(points - [distance + delta, 0], 0, SurveyTurn.rate * direction)
                       for delta in (-.01, 0., .01)):
                    attempt = cls(now, odom, distance, direction)
                    if SurveyTurn.full_sweep(points - [distance, 0], direction):
                        return attempt
                    fallback = fallback or attempt
        return fallback

    def command(self, now, odom, floor, pose, points):
        x, y, a = self.start
        dx, dy = odom[0] - x, odom[1] - y
        travel = dx*math.cos(a) + dy*math.sin(a)
        if (now - self.since > 2.4 or travel < -.006 or travel > self.distance + .015
                or abs(math.remainder(odom[2] - a, math.tau)) > .08
                or abs(dx*math.sin(a) - dy*math.cos(a)) > .012):
            raise ValueError("Манёвр остановлен. Проверьте колёса и путь")
        if travel >= self.distance - .002:
            return ZERO
        if not self.clear(floor, pose, points, self.distance - travel):
            raise ValueError("Путь впереди перекрыт. Манёвр остановлен")
        return self.speed, 0.
