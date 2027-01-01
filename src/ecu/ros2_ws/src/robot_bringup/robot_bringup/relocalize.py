"""Global, stationary scan matching on a saved grid or a frozen SLAM draft."""

import math
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def usable(scan):
    ranges = np.linalg.norm(scan, axis=1)
    return scan[(ranges <= 8) & (ranges > 0.06)]


def near(a, b, distance, angle):
    return (
        math.dist(a[:2], b[:2]) <= distance
        and abs(math.remainder(a[2] - b[2], math.tau)) <= angle
    )


HINT_RADIUS = 0.8
HINT_ANGLE = math.pi / 4


def within_hint(pose, hint):
    return math.dist(pose[:2], hint[:2]) <= HINT_RADIUS and (
        hint[2] is None
        or abs(math.remainder(pose[2] - hint[2], math.tau)) <= HINT_ANGLE
    )


class Locator:
    def __init__(self, floor):
        self.r = floor.r
        self.origin = floor.origin
        self.raw = floor.raw  # virtual walls and user annotations are not laser returns
        # A border allows vectorized indexing for every yaw, including off-map rays.
        self.pad = math.ceil(8.4 / self.r)
        # SLAM Toolbox sometimes clips the outermost wall cells at the
        # grid boundary. Treat a cropped edge as weaker evidence than a hit.
        known = (self.raw >= 0) & (self.raw < 25)
        border = known.copy()
        border[1:-1, 1:-1] = False
        walls = self.raw >= 50
        self.occupied = np.pad(walls, self.pad).ravel()
        margin = math.ceil(0.20 / self.r)
        dist = distance_transform_edt(~np.pad(walls, margin)) * self.r
        self.measured = np.pad((dist < 0.14) & walls.any(), self.pad - margin).ravel()
        if border.any():
            edge_distance = distance_transform_edt(~np.pad(border, margin)) * self.r
            dist = np.minimum(dist, np.hypot(edge_distance, 0.045))
        self.distance = np.pad(
            dist.astype(np.float32), self.pad - margin, constant_values=20
        )
        self.pitch = self.distance.shape[1]

    def _index(self, xy):
        ij = np.floor((xy - self.origin) / self.r).astype(np.int32) + self.pad
        return ij[..., 0] + ij[..., 1] * self.pitch

    def _scores(self, poses, points, field):
        x, y, a = poses.T[:, :, None]
        u, v = points.T
        c, s = np.cos(a), np.sin(a)
        px = np.floor((x + c * u - s * v - self.origin[0]) / self.r).astype(np.int32)
        py = np.floor((y + s * u + c * v - self.origin[1]) / self.r).astype(np.int32)
        ids = px + self.pad + (py + self.pad) * self.pitch
        return field[ids].mean(axis=1)

    def agreement(self, pose, scan, *, minimum_measured=0.30):
        """Fraction of returns near real mapped obstacles, including dynamic clutter."""
        points = usable(scan)
        if len(points) < 60 or not self.free(pose):
            return 0.0
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        ids = self._index(points @ np.array([[c, s], [-s, c]]) + [x, y])
        # A cropped map edge alone must never establish a pose.
        if np.mean(self.measured[ids]) < minimum_measured:
            return 0.0
        return float(np.mean(self.distance.ravel()[ids] < 0.14))

    def draft_match(self, pose, points):
        # A cropped map edge can explain missing wall cells, but it cannot
        # substitute for a majority of hits on real, mapped obstacles.
        return self.agreement(pose, points, minimum_measured=0.60) >= 0.80

    def free(self, pose):
        x, y = np.floor((np.asarray(pose[:2]) - self.origin) / self.r).astype(int)
        h, w = self.raw.shape
        return 0 <= x < w and 0 <= y < h and 0 <= self.raw[y, x] < 25

    def _polish(self, pose, points):
        """Continuous fine alignment to cell centres. Moving objects get low weight."""
        u, v = points.T

        def residual(delta):
            x, y, a = pose + delta
            c, s = math.cos(a), math.sin(a)
            col = (x + c * u - s * v - self.origin[0]) / self.r + self.pad - 0.5
            row = (y + s * u + c * v - self.origin[1]) / self.r + self.pad - 0.5
            return map_coordinates(
                self.distance, (row, col), order=1, output=np.float64, cval=20
            )

        result = least_squares(
            residual,
            np.zeros(3),
            bounds=([-0.07, -0.07, -0.04], [0.07, 0.07, 0.04]),
            loss="cauchy",
            f_scale=0.045,
            max_nfev=16,
        )
        return (pose + result.x).tolist()

    def search(self, scan, hint=None, *, for_consensus=False):
        """Coarse global correlation, then refine several competing pose hypotheses."""
        points = usable(scan)
        if len(points) < 80 or not self.occupied.any():
            return None
        # While being carried, nearby hands or legs can dominate the returns.
        if for_consensus and np.mean(np.linalg.norm(points, axis=1) > 0.6) < 0.30:
            return None
        stride = max(1, round((0.12 if hint else 0.16) / self.r))
        valid = (self.raw >= 0) & (self.raw < 25)
        cells = np.argwhere(valid[::stride, ::stride])[:, ::-1] * stride
        if not len(cells):
            return None
        xy = self.origin + (cells + 0.5) * self.r
        angles = np.arange(60) * (math.tau / 60)
        if hint:
            xy = xy[
                np.linalg.norm(xy - hint[:2], axis=1) <= HINT_RADIUS + stride * self.r
            ]
            if not len(xy):
                return None
            if hint[2] is not None:
                angles = hint[2] + np.arange(-8, 9) * (math.tau / 60)
        centers = self._index(xy)
        # Limit the working set on the Jetson, even for large maps.
        sample = points[np.linspace(0, len(points) - 1, 72, dtype=int)]
        field = np.exp(-0.5 * (self.distance.ravel() / 0.16) ** 2)
        candidates = []
        for a in angles:
            c, s = math.cos(a), math.sin(a)
            offsets = np.rint(sample @ np.array([[c, s], [-s, c]]) / self.r).astype(
                np.int32
            )
            offsets = offsets[:, 0] + self.pitch * offsets[:, 1]
            scores = np.concatenate(
                [
                    field[centers[i : i + 4096, None] + offsets].mean(axis=1)
                    for i in range(0, len(centers), 4096)
                ]
            )
            k = min(len(scores), 16)
            best = np.argpartition(scores, -k)[-k:]
            candidates.extend((scores[i], *xy[i], a) for i in best)
        poses = np.array(sorted(candidates, reverse=True)[:256])[:, 1:]
        steps = np.array(list(product((-1, 0, 1), repeat=3)))
        for scale in (2, 4, 8):
            delta = steps * [
                stride * self.r / scale,
                stride * self.r / scale,
                math.tau / 60 / scale,
            ]
            field = np.exp(-0.5 * (self.distance.ravel() / (0.04 + 0.12 / scale)) ** 2)
            trial = (poses[:, None, :] + delta).reshape(-1, 3)
            scores = self._scores(trial, sample, field).reshape(len(poses), -1)
            poses += delta[scores.argmax(axis=1)]
        poses = np.array(
            [p for p in poses if self.free(p) and (not hint or within_hint(p, hint))]
        )
        if not len(poses):
            return None
        scores = self._scores(poses, points, field)
        # Beams cannot pass through an intervening mapped wall. This helps
        # distinguish a doorway from the same room seen the other way round.
        through = np.zeros((len(poses), len(sample)), dtype=bool)
        x, y, a = poses.T[:, :, None]
        u, v = sample.T
        c, s = np.cos(a), np.sin(a)
        dx, dy = c * u - s * v, s * u + c * v
        length = np.hypot(u, v)
        dx /= length
        dy /= length
        for t in np.arange(0.10, length.max() - 0.12, self.r):
            px = np.floor((x + dx * t - self.origin[0]) / self.r).astype(np.int32)
            py = np.floor((y + dy * t - self.origin[1]) / self.r).astype(np.int32)
            through |= (t < length - 0.12) & self.occupied[
                px + self.pad + (py + self.pad) * self.pitch
            ]
        scores -= through.mean(axis=1)
        best = scores.argmax()
        result = poses[best].tolist()
        margin = 0.085
        if hint:
            # Preview only. The operator must confirm and AMCL independently
            # validates against a new scan.
            margin = 0.055
            if scores[best] < 0.34:
                return None
            fitted = self._polish(poses[best], points)
            if not within_hint(fitted, hint) or self.agreement(fitted, points) < 0.56:
                return None
            result = fitted
        elif scores[best] < 0.55:
            # Reflections and changed furniture penalize rays crossing old
            # obstacles. Accept a *vote* only with stronger endpoint support
            # and a larger lead over any other room or heading.
            if not for_consensus or scores[best] < 0.39:
                return None
            margin = 0.14
            result = self._polish(poses[best], points)
            if self.agreement(result, points) < 0.80:
                return None
        elif self.agreement(result, points) < 0.70:
            return None
        # A second credible room or heading is a reason to ask for a manual hint.
        for p, score in zip(poses, scores):
            if score >= scores[best] - margin and not near(result, p, 0.28, 0.20):
                return None
        result[2] = math.remainder(result[2], math.tau)
        return result


class Search:
    """Only submit a search after settling. Discard results if the scan changes."""

    def __init__(self, floor):
        self.locator = Locator(floor)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="locate")
        self.job = self.reference = None
        self.since = self.retry = 0
        self.ambiguous = False
        self.votes = []

    def reset(self):
        if self.job is not None:
            self.job.cancel()
        self.job = self.reference = None
        self.ambiguous = False
        self.retry = 0
        self.votes.clear()

    def agrees(self, pose, points):
        return self.locator.agreement(pose, points) >= 0.70

    def match(self, points):
        return self.locator.search(points, for_consensus=True)

    def update(self, now, points):
        if (
            self.reference is None
            or np.mean(
                self.reference.query(points, distance_upper_bound=0.09)[0] < 0.09
            )
            < 0.82
        ):
            self.reset()
            self.reference = cKDTree(points)
            self.since = now
            return None
        if self.job is None:
            if now - self.since >= 0.65 and now >= self.retry:
                self.job = self.worker.submit(self.match, points.copy())
            return None
        if not self.job.done():
            return None
        job, self.job = self.job, None
        result = job.result()
        if result is None or not self.agrees(result, points):
            self.votes.clear()
            self.ambiguous = True
            self.retry = now + 3.0
            return None
        # Each vote comes from a distinct scan and an independent global
        # search. Compare all pairs so a drifting match cannot walk the pose.
        if any(not near(result, p, 0.08, 0.08) for p in self.votes):
            self.votes.clear()
        self.ambiguous = False
        self.votes.append(result)
        if len(self.votes) < 3:
            return None
        # Use the middle measured pose, not a component-wise average of yaw
        # (which wraps at ±pi). Check it against the most recent scan too.
        pose = min(
            self.votes,
            key=lambda p: sum(
                math.dist(p[:2], q[:2]) + abs(math.remainder(p[2] - q[2], math.tau))
                for q in self.votes
            ),
        )
        self.reset()
        return pose if self.agrees(pose, points) else None


class DraftSearch(Search):
    """One bounded automatic attempt per pause. Hints still use the same worker."""

    def __init__(self, floor):
        super().__init__(floor)
        self.remaining = 9
        self.last_stamp = None
        self.anchor = None

    def disable(self):
        self.reset()
        self.remaining = 0

    @property
    def enabled(self):
        return self.remaining > 0 or self.job is not None

    def agrees(self, pose, points):
        return self.locator.draft_match(pose, points)

    def match(self, points):
        pose = super().match(points)
        return pose if pose is not None and self.agrees(pose, points) else None

    def candidate(self, now, stamp_ns, points, odom):
        if not self.enabled or (
            self.last_stamp is not None and stamp_ns <= self.last_stamp
        ):
            return None
        self.last_stamp = stamp_ns
        if self.reference is None or not near(odom, self.anchor, 0.015, 0.025):
            self.reset()
            self.anchor = tuple(odom)
        pending = self.job is not None
        pose = self.update(now, points)
        if not pending and self.job is not None:
            self.remaining -= 1
        if pose is not None or not self.enabled:
            # Even a failed reload must leave the checkpoint for manual recovery.
            self.disable()
        return pose
