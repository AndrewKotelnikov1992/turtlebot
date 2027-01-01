"""Resume online SLAM after a carry, without feeding an unverified scan stream."""

import math
import os
import tempfile
import time
from pathlib import Path

from slam_toolbox.srv import DeserializePoseGraph, SerializePoseGraph

from .motion import LIDAR_X, offset_pose
from .relocalize import near


class DraftResume:
    """One paused graph. Reuse its pristine checkpoint if a trial fails."""

    def __init__(self, save, load):
        self.save = save
        self.load = load
        self.id = os.urandom(8).hex()
        self.directory = tempfile.TemporaryDirectory(prefix="tb-draft-")
        self.base = str(Path(self.directory.name) / "paused")
        self.stage = None
        self.locked = False
        self.error = None
        self.future = None

    def begin(self, target, odom, *, automatic=False):
        if self.stage or (self.future and not self.future.done()):
            raise ValueError("Дождитесь ответа SLAM")
        if not (self.save.service_is_ready() and self.load.service_is_ready()):
            raise ValueError("SLAM ещё не готов к продолжению карты")
        self.automatic = automatic
        self.target, self.odom = target, odom
        self.error = self.stamp = self.estimate = None
        self.deadline = time.monotonic() + 12
        if self.locked:
            self.reload()
        else:
            self.base = str(Path(self.directory.name) / os.urandom(8).hex())
            self.future = self.save.call_async(
                SerializePoseGraph.Request(filename=self.base)
            )
            self.stage = "save"

    def reload(self):
        req = DeserializePoseGraph.Request(filename=self.base)
        req.match_type = req.START_AT_GIVEN_POSE
        req.initial_pose.x, req.initial_pose.y, req.initial_pose.theta = map(
            float, offset_pose(self.target, LIDAR_X)
        )
        # From now on, even a return to the old spot must use the checkpoint.
        self.locked = True
        self.future = self.load.call_async(req)
        self.stage = "load"

    def cancel(self, text):
        self.stage = None
        self.error = text

    def observe(self, stamp, estimate):
        if self.stage == "verify" and stamp == self.stamp:
            self.estimate = offset_pose(estimate, -LIDAR_X)

    def matches(self, locator, pose, points):
        if self.automatic:
            return locator.draft_match(pose, points)
        return locator.agreement(pose, points) >= 0.55

    def advance(self, msg, points, locator, publish, pose, tf_stamp):
        """Called only for fresh stationary scans. True releases the scan gate."""
        if self.stage in ("save", "load"):
            if not self.future.done():
                return False
            result = self.future.result()
            if self.stage == "save":
                if result.result != result.RESULT_SUCCESS or not all(
                    Path(self.base + suffix).stat().st_size
                    for suffix in (".posegraph", ".data")
                ):
                    raise ValueError("Не удалось сохранить граф черновика")
                self.reload()
                return False
            # Humble's deserialize response is empty. Require a matching pose
            # message for this exact scan, plus an updated map -> odom transform.
            self.stamp = msg.header.stamp
            self.stage = "verify"
            publish(msg)
            return False
        if self.estimate is None:
            return False
        if (
            not near(self.target, self.estimate, 0.18, math.radians(9))
            or not self.matches(locator, self.estimate, points)
        ):
            raise ValueError(
                "SLAM не подтвердил позицию. Укажите точку и направление ещё раз"
            )
        if (
            pose is None
            or tf_stamp < self.stamp.sec * 10**9 + self.stamp.nanosec
            or not near(pose, self.estimate, 0.06, 0.05)
        ):
            # A second stationary scan refreshes the map transform if needed.
            publish(msg)
            return False
        return True
