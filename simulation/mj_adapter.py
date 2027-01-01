"""MuJoCo sensor bridge and scoring, independent from ROS and its clock."""

import math
import time

import numpy as np


class PhysicalApartment:
    """Keep simulated world coordinates strictly out of the wheel messages."""

    def __init__(self, path, scenario, start=None):
        from apartment import Apartment
        from mj_scene import Physics

        if not isinstance(scenario, dict):
            raise ValueError("Expected a JSON scenario object")
        obstacles = scenario.get("obstacles", [])
        grip = float(scenario.get("grip", .8))
        if not isinstance(obstacles, list) or not math.isfinite(grip) or grip <= 0:
            raise ValueError("Invalid obstacles or grip")
        if start is None:
            start = scenario.get("start")
        if start is not None and (len(start) != 3 or not all(map(math.isfinite, start))):
            raise ValueError("Expected a finite start [x, y, yaw]")
        self.map = Apartment(path, start)
        self.scenario = dict(start=self.map.pose, obstacles=obstacles, grip=grip)
        if scenario.get("items"):
            self.scenario["items"] = scenario["items"]
        self.engine = Physics(self.map.floor, obstacles=obstacles, grip=grip)
        self.engine.reset(self.map.pose)
        self.pose = self.engine.pose
        self.wheel_pose = (0., 0., 0.)
        self.travel = self.elapsed = 0.
        self.contacts = 0
        self.contact_kind = None
        self.released_at = None
        self.resumed = False

    def advance(self, v, w, dt=.05):
        v_enc, w_enc = map(float, self.engine.advance(v, w, dt))
        pose = tuple(map(float, self.engine.pose))
        if not all(map(math.isfinite, (*pose, v_enc, w_enc))):
            raise RuntimeError("Invalid simulated motion")
        x, y, yaw = self.wheel_pose
        angle = w_enc * dt
        # Integrate encoder travel even if the body is stationary or sliding.
        self.wheel_pose = (
            x + v_enc * dt * math.cos(yaw + angle / 2),
            y + v_enc * dt * math.sin(yaw + angle / 2),
            math.remainder(yaw + angle, math.tau),
        )
        self.travel += math.dist(self.pose[:2], pose[:2])
        self.pose = pose
        self.elapsed += dt
        if self.engine.contacts != self.contacts:
            self.contacts = self.engine.contacts
            self.contact_kind = self.engine.last_contact_kind
            self.resumed = False
            self.released_at = None
        if self.engine.contact_kind or v <= 0.:
            self.released_at = None
        elif self.contacts and not self.resumed:
            # A backup, pivot or spinning wheels alone is not continuation.
            if self.released_at is None:
                self.released_at = pose[:2]
            self.resumed = math.dist(self.released_at, pose[:2]) >= .15
        return v_enc, w_enc

    def scan(self):
        from robot_bringup.motion import LIDAR_X

        ranges = np.asarray(self.engine.scan())
        if ranges.shape != (455,) or np.any(np.isnan(ranges) | (ranges < 0)):
            raise RuntimeError("Invalid simulated scan")
        # Only count actual returns, never missing rays or space behind a mirror.
        f = self.map.floor
        valid = np.isfinite(ranges) & (ranges >= .03) & (ranges <= 10.)
        if valid.any():
            distances = np.minimum(ranges[valid], self.engine.raw_ranges[valid])
            ray = self.map.ray[:np.searchsorted(self.map.ray, distances.max())]
            yaw = self.pose[2]
            angles = yaw + self.map.angles[valid, None]
            x = self.pose[0] + LIDAR_X * math.cos(yaw) - f.origin[0]
            y = self.pose[1] + LIDAR_X * math.sin(yaw) - f.origin[1]
            i = np.floor((x + np.cos(angles) * ray) / f.r).astype(np.int32)
            j = np.floor((y + np.sin(angles) * ray) / f.r).astype(np.int32)
            visible = ((ray < distances[:, None]) & (i >= 0) & (i < f.w)
                       & (j >= 0) & (j < f.h))
            self.map.seen[j[visible], i[visible]] = True
        return ranges

    def metrics(self):
        return dict(
            metres=round(self.travel, 3), contacts=int(self.contacts),
            coverage=round(float(self.map.seen[self.map.access].mean()), 4),
            pose=self.pose, wheel_pose=self.wheel_pose, contact_kind=self.contact_kind,
            in_contact=self.engine.contact_kind is not None, resumed=self.resumed,
            elapsed=round(self.elapsed, 2), stamp=time.monotonic(), scenario=self.scenario,
        )


def outcome(metrics, state, timed_out):
    """A low obstacle allows one contact only if the robot then drives on."""
    if time.monotonic() - metrics["stamp"] > 1.:
        raise RuntimeError("MuJoCo stopped updating sensor data")
    if metrics["contacts"] and (
        metrics["contacts"] > 1 or metrics["contact_kind"] not in ("bar", "carpet")
    ):
        return "collision"
    if timed_out:
        return "timeout"
    if state["mode"] != "idle":
        return "running"
    if metrics["contacts"] and (metrics["in_contact"] or not metrics["resumed"]):
        return "no_continuation"
    if metrics["metres"] <= .3:
        return "no_progress"
    if not state["saved"]:
        return "paused"
    if metrics["coverage"] < .95:
        return "incomplete"
    return "complete"
