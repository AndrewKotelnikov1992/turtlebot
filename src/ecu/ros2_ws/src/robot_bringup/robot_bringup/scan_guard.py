"""Reject scans inconsistent with wheel travel before they reach online SLAM."""

import math

import numpy as np
from scipy.spatial import cKDTree


class ScanGuard:
    def __init__(self):
        self.reference = None
        self.pose = None
        self.lost = False
        self.bad = self.good = 0
        self.anchor = None
        self.slip_votes = 0
        self.slipping = False

    def _stationary_under_drive(self, points, odom, world, stamp):
        # The short carry reference advances every 5 cm / 5 degrees and
        # can follow spinning wheels. Compare against a longer fixed baseline.
        if stamp is None:
            self.anchor = None
            self.slip_votes = 0
            return False
        if self.anchor is None or not 0 < stamp - self.anchor[0] <= 1.5:
            self.anchor = (stamp, tuple(odom), cKDTree(world))
            self.slip_votes = 0
            return False
        start, pose, tree = self.anchor
        travel = math.dist(pose[:2], odom[:2])
        turn = abs(math.remainder(odom[2] - pose[2], math.tau))
        if stamp - start < .32 or (travel < .10 and turn < .32):
            return False
        c, s = math.cos(pose[2]), math.sin(pose[2])
        fixed = points @ np.array([[c, s], [-s, c]]) + pose[:2]
        still = np.mean(tree.query(fixed, distance_upper_bound=.09)[0] < .09)
        moved = np.mean(tree.query(world, distance_upper_bound=.09)[0] < .09)
        if still >= .80 and still - moved >= .32:
            self.slip_votes += 1
            return True
        self.anchor = (stamp, tuple(odom), cKDTree(world))
        self.slip_votes = 0
        return False

    def accept(self, points, odom, drive_stamp=None):
        """Compare endpoints in odom. Never advance the reference on a mismatch."""
        x, y, a = odom
        c, s = math.cos(a), math.sin(a)
        world = points @ np.array([[c, s], [-s, c]]) + [x, y]
        if not self.lost and self._stationary_under_drive(points, odom, world, drive_stamp):
            # Withhold the very first suspect frame from the pose graph.
            if self.slip_votes >= 2:
                self.slipping = self.lost = True
                self.good = 0
            return False
        if self.reference is not None:
            distances = self.reference.query(world, distance_upper_bound=0.35)[0]
            # Allow for scan timing and the larger spacing of distant returns.
            tolerance = 0.10 + 0.03 * np.linalg.norm(points, axis=1)
            overlap = np.mean(distances < tolerance)
            if overlap < (0.75 if self.lost else 0.58):
                self.good = 0
                self.bad += 1
                if self.bad >= 3:
                    self.lost = True
                return False
            self.bad = 0
            if self.lost:
                self.good += 1
                if self.good < 5:
                    return False
                self.lost = self.slipping = False
                self.anchor = None
                self.slip_votes = 0
        # A rolling reference while the wheels stand still would follow a slow lift.
        if (
            self.reference is None
            or math.dist(odom[:2], self.pose[:2]) >= 0.05
            or abs(math.remainder(a - self.pose[2], math.tau)) >= 0.08
        ):
            self.pose = tuple(odom)
            self.reference = cKDTree(world)
        return True
