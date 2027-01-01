"""Display-only dock landmark. Never used as a motion target."""

import hashlib
import json
import math
from collections import deque
from statistics import median


def observed_station(state):
    """Project the centre of the dock face from base_footprint into map."""
    pose, dock = state.get("pose"), state.get("dock")
    if (
        not pose
        or not dock
        or not state.get("map")
        or state.get("fault")
        or state.get("mode") != "idle"
        or state.get("speed") != [0, 0]
        or state.get("scan_age") is None
        or state["scan_age"] > 0.45
        or state.get("odom_age") is None
        or state["odom_age"] > 0.35
    ):
        return None
    d, offset = dock["range_m"], dock["offset_m"]
    if not (0.15 < d < 0.65 and abs(offset) <= 0.045):
        return None
    # Without electrical evidence, require the flat face and the slopes of
    # both chamfers to agree with the physical profile in several scans.
    if not state.get("charging_likely"):
        profile = [
            (y - offset, -x - d)
            for x, y in state["scan"]
            if abs(y - offset) < 0.1 and x < 0
        ]
        if sum(abs(y) < 0.04 and abs(depth) < 0.012 for y, depth in profile) < 3:
            return None
        for sign in (-1, 1):
            wing = [
                y
                for y, depth in profile
                if 0.05 < sign * y < 0.10
                and depth > 0.012
                and abs(depth - 1.15 * (abs(y) - 0.039)) < 0.015
            ]
            if len(wing) < 2 or max(wing) - min(wing) < 0.012:
                return None
    x, y, a = pose
    c, s = math.cos(a), math.sin(a)
    return [x - d * c - offset * s, y - d * s + offset * c]


class DockMarker:
    def __init__(self, directory):
        self.directory = directory
        self.path = directory / "dock-marker.json"
        self.session = self.key = self.point = self.last = None
        self.samples = deque(maxlen=6)

    def identity(self, state):
        # The map server writes a unique PGM filename in home.yaml on each
        # save. Before saving, use the socket created once per SLAM session.
        stat = (self.directory / "home.sock").stat()
        session = f"draft-{stat.st_ino}-{stat.st_ctime_ns}"
        if not state.get("saved"):
            return session, session
        return session, hashlib.sha256(
            (self.directory / "home.yaml").read_bytes()
        ).hexdigest()

    def visible(self, state):
        try:
            if self.point and self.identity(state)[1] == self.key:
                return self.point
        except OSError:
            pass
        return None

    def read(self, key):
        try:
            record = json.loads(self.path.read_text())
            p = record["point"]
            if (
                record["map"] == key
                and len(p) == 2
                and all(math.isfinite(v) for v in p)
            ):
                return p
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return None

    def write(self, key, point):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"map": key, "point": point}, allow_nan=False))
        tmp.replace(self.path)

    def update(self, state, now):
        session, key = self.identity(state)
        if key != self.key or session != self.session:
            point = self.read(key)
            if (
                state.get("mapping")
                and state.get("saved")
                and self.session == session
                and self.point
            ):
                # The current SLAM session just published a saved map.
                point = self.point
                self.write(key, point)
            self.session, self.key, self.point = session, key, point
            self.samples.clear()
        observation = observed_station(state)
        if self.last is None or now - self.last > 1.5 or observation is None:
            self.samples.clear()
        self.last = now
        if observation is None:
            return
        if self.samples and math.dist(self.samples[0], observation) > 0.035:
            self.samples.clear()
        self.samples.append(observation)
        if len(self.samples) < self.samples.maxlen:
            return
        point = [round(median(axis), 3) for axis in zip(*self.samples)]
        if self.point is None or math.dist(point, self.point) > 0.05:
            self.write(key, point)
            self.point = point
