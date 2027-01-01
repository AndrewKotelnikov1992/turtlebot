"""Map operations in ROS coordinates. Row zero is the bottom edge of the map."""

import io
import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def atomic(path, data):
    tmp = Path(str(path) + ".new")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def xy(point):
    if (
        not isinstance(point, list)
        or len(point) != 2
        or not all(
            type(v) in (int, float) and math.isfinite(v) and abs(v) <= 200
            for v in point
        )
    ):
        raise ValueError("Некорректные координаты")
    return point


def annotation(item):
    kind = item["kind"]
    name = item["name"].strip()
    if (
        not name
        or len(name) > 48
        or kind not in ("point", "room", "wall", "zone", "carpet", "home")
    ):
        raise ValueError("Укажите тип и название")
    pts = [xy(p) for p in item["points"]]
    minimum = {"point": 1, "home": 1, "wall": 2}.get(kind, 3)
    if not minimum <= len(pts) <= (1 if minimum == 1 else 120):
        raise ValueError("Проверьте число точек")
    angle = float(item.get("yaw", 0.0))
    if not math.isfinite(angle):
        raise ValueError("Проверьте направление")
    return {"name": name, "kind": kind, "points": pts, "yaw": angle}


class ContactMemory:
    """Short-lived possible low obstacles in this map frame, never SLAM data."""

    def __init__(self):
        self._hits = []

    def __bool__(self):
        return bool(self._hits)

    @property
    def polygons(self):
        return [polygon for _, polygon in self._hits]

    def add(self, now, pose):
        # The axle is ~5 cm behind the front panel. A low obstruction may
        # contact either corner. Keep the rear strip clear for a safe retreat.
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        polygon = [(x + u*c - v*s, y + u*s + v*c)
                   for u, v in ((.07, .15), (.27, .15), (.27, -.15), (.07, -.15))]
        self._hits = [(t, p) for t, p in self._hits
                      if any(math.dist(q, r) > .04 for q, r in zip(p, polygon))]
        self._hits.append((now, polygon))
        del self._hits[:-24]

    def near(self, pose):
        return any(math.dist(q, pose[:2]) < .5 for _, p in self._hits for q in p)

    def expire(self, now):
        # Called while idle only; never remove a barrier during a mission.
        before = len(self._hits)
        self._hits = [(t, p) for t, p in self._hits if now - t < 300.]
        return len(self._hits) != before


class Exploration:
    """Track actual Nav2 arrivals separately from departure and skipped goals."""

    def __init__(self, rescanned=False):
        self.rescanned = rescanned
        self.arrivals = []
        self.deferred = []
        self.revisited = []
        self.trail = []
        self.backtracks = []
        self.returning = False
        self.last_failure = None
        self.repositions = []
        self.detours = []
        self.pending_retry = False
        self.survey_step = False
        self.survey_starts = []
        self.wait_revision = None
        self.arrived = False
        self.visited = []
        self.failures = 0
        self.empty_since = None
        self.empty_revision = None
        self.empty_count = 0

    def allow_detour(self, patch):
        # Count even repeated visits to a single merged patch. Keep the
        # attempt budget independent from map lifetime and deduplication.
        if len(self.detours) >= 6 or sum(math.dist(p, patch) < .45 for p in self.detours) >= 2:
            return False
        self.detours.append(patch)
        return True

    def next_view(self, floor, pose, revision):
        """Bound corridor probes independently from navigation arrivals."""
        if (not self.rescanned or self.arrived or self.returning
                or len(self.survey_starts) >= 3
                or (not self.survey_starts and self.visited)
                or any(old == revision or math.dist(pos, pose[:2]) < .18
                       for pos, old in self.survey_starts)):
            return None
        goal = floor.survey_goal(pose)
        if goal:
            self.survey_starts.append((tuple(pose[:2]), revision))
            self.survey_step = True
        return goal

    def remember(self, pose):
        """Keep recent map poses, discarding the trail on a discontinuity."""
        if self.trail:
            step = math.dist(pose[:2], self.trail[-1][:2])
            if step > 0.22:
                self.trail.clear()
            elif step < 0.035:
                return
        self.trail.append(tuple(pose))
        del self.trail[:-400]

    def straight_back(self, pose):
        # Only retrace a contiguous, nearly straight approach. The rear scan
        # and swept map tests are still required at every tick.
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        distance = 0.
        for px, py, _ in reversed(self.trail):
            dx, dy = px - x, py - y
            back = -dx*c - dy*s
            if (abs(dx*s - dy*c) > .025 or back < distance - .01
                    or back > distance + .09 or back > .32):
                break
            distance = max(distance, back)
        return distance

    def refuge(self, floor, pose):
        if len(self.backtracks) >= 3:
            return None
        for p in reversed(self.trail):
            if not .48 <= math.dist(p[:2], pose[:2]) <= 2.5:
                continue
            if any(math.dist(p[:2], q[:2]) < .48 for q in self.backtracks):
                continue
            if floor.valid(p) and floor.clearance[floor.cell(p)[::-1]] >= .43 and floor.allowed(p):
                return list(p)
        return None

    def record(self, goal, success):
        if self.returning:
            self.returning = False
            self.pending_retry = True
            self.empty_count = 0
            self.empty_since = self.empty_revision = None
            if success:
                self.retry_failed(None)
            return
        if not success:
            self.last_failure = goal
            if not any(math.dist(goal[:2], q[:2]) < .32 for q in self.deferred):
                self.deferred.append(goal)
        if success and not self.survey_step:
            self.arrivals.append(goal)
            self.pending_retry = False
        self.arrived |= success and not self.survey_step
        self.survey_step = False
        self.visited.append(goal)
        self.failures = 0 if success else self.failures + 1
        self.empty_since = self.empty_revision = None
        self.empty_count = 0

    def revisit(self, floor, pose):
        # Only retry openings still present on the latest map, never old
        # coordinates next to a single unknown pixel or behind a new wall.
        if not self.deferred or len(self.revisited) == len(self.deferred):
            return None
        candidates = floor.frontiers(pose, self.arrivals)
        for q in self.deferred:
            if q in self.revisited:
                continue
            self.revisited.append(q)
            for p in candidates:
                if math.dist(p[:2], q[:2]) < .32:
                    return p
        return None

    def maneuvers(self, pose, blocked_turn=None, *, obstructed=False):
        # 0 = straight reverse, +/-1 = direction of the survey turn.
        nearby = [action for start, action in self.repositions
                  if math.dist(pose[:2], start) < 0.45]
        if ((not self.failures and blocked_turn is None and not obstructed)
                or len(nearby) >= 3 or len(self.repositions) >= 6):
            return []
        choices = [0] if nearby.count(0) < 2 else []
        return choices + [d for d in (1, -1) if d != blocked_turn and d not in nearby]

    def retry_failed(self, revision):
        # Keep arrivals excluded. A new viewpoint can reopen failed goals,
        # but cannot by itself turn an interrupted mission into a complete map.
        if self.failures:
            del self.visited[-self.failures:]
            self.pending_retry = True
        self.failures = self.empty_count = 0
        self.empty_since = self.empty_revision = None
        self.wait_revision = revision

    def empty(self, now, revision):
        # A single partial SLAM update after moving is not evidence of completion.
        if self.empty_since is None:
            self.empty_since = now
        if self.empty_revision != revision:
            self.empty_revision = revision
            self.empty_count += 1
        if self.empty_count >= 3:
            return "complete" if self.arrived and not self.failures and not self.pending_retry else "blocked"
        if now - self.empty_since >= 6:
            return "stale"
        return None


class Floor:
    def __init__(self, data, resolution, origin, items, avoid=(), contacts=()):
        self.raw = np.asarray(data, dtype=np.int8)
        self.r = resolution
        self.origin = np.array(origin)
        self.h, self.w = self.raw.shape
        mask = Image.new("L", (self.w, self.h))
        draw = ImageDraw.Draw(mask)
        for obj in items:
            points = [self.cell(p) for p in obj["points"]]
            if obj["kind"] == "wall":
                draw.line(points, fill=1, width=max(2, round(0.08 / self.r)))
            if obj["kind"] == "zone":
                draw.polygon(points, fill=1)
        self.forbidden = np.asarray(mask) > 0
        self.grid = np.where(self.forbidden, 100, self.raw).astype(np.int8)
        # Recovery patches affect both Nav2 and frontier selection for this run
        # only. Keep the SLAM image and the user's permanent exclusions intact.
        for point in avoid:
            x, y = self.cell(point)
            radius = math.ceil(0.10 / self.r)
            self.grid[
                max(0, y - radius) : max(0, y + radius + 1),
                max(0, x - radius) : max(0, x + radius + 1),
            ] = 100
        self.contact_points = None
        if contacts:
            contact_mask = Image.new("L", (self.w, self.h))
            draw = ImageDraw.Draw(contact_mask)
            for polygon in contacts:
                draw.polygon([self.cell(p) for p in polygon], fill=1)
            rows, cols = np.nonzero(np.asarray(contact_mask))
            self.grid[rows, cols] = 100
            self.contact_points = self.origin + (np.column_stack((cols, rows)) + .5) * self.r
        self.free = (self.grid >= 0) & (self.grid < 25)
        self.clearance = (
            ndi.distance_transform_edt(np.pad(self.free, 1))[1:-1, 1:-1] * self.r
        )

    def with_contacts(self, points, pose):
        """Supplement the collision check only; never feed synthetic scans to SLAM."""
        if self.contact_points is None or len(points) < 40:
            return points
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        local = (self.contact_points - [x, y]) @ np.array([[c, -s], [s, c]])
        return np.vstack((points, local))

    def cell(self, p):
        return tuple(
            np.floor((np.asarray(p[:2]) - self.origin) / self.r).astype(int).tolist()
        )

    def world(self, x, y):
        return (self.origin + (np.array([x, y]) + 0.5) * self.r).tolist()

    def valid(self, p):
        x, y = self.cell(p)
        # OccupancyGrid resolution is float32. Five 4 cm cells evaluate
        # to 0.1999999955 m even on an exactly axis-aligned wall.
        return 0 <= x < self.w and 0 <= y < self.h and self.clearance[y, x] >= .20 - 1e-8

    def allowed(self, p):
        if not self.forbidden.any():
            return True
        x, y = self.cell(p)
        n = math.ceil(0.27 / self.r)
        if not (0 <= x < self.w and 0 <= y < self.h):
            return False
        return not self.forbidden[
            max(0, y - n) : y + n + 1, max(0, x - n) : x + n + 1
        ].any()

    def forward_free(self, pose, distance):
        """Check the newly swept strip using the padded physical front edge."""
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        pad = self.r / math.sqrt(2)
        i, j = self.cell(pose)
        n = math.ceil((.24 + distance) / self.r) + 1
        yy, xx = np.ogrid[j-n:j+n+1, i-n:i+n+1]
        dx = self.origin[0] + (xx + .5)*self.r - x
        dy = self.origin[1] + (yy + .5)*self.r - y
        front, side = dx*c + dy*s, dy*c - dx*s
        rows, cols = np.nonzero((front >= -pad) & (front <= .063 + distance + pad)
                                & (abs(side) <= .14 + pad))
        rows += j-n
        cols += i-n
        if (not len(rows) or rows.min() < 0 or cols.min() < 0
                or rows.max() >= self.h or cols.max() >= self.w):
            return False
        return bool(self.free[rows, cols].all()) and self.allowed(
            (x + distance*c, y + distance*s)
        )

    def rear_free(self, pose, distance, *, compact=False):
        """Check the swept rear footprint, including unknown and forbidden cells."""
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        # Half the projection of a square cell on either robot axis. Every
        # intersecting cell must overlap both intervals, including at a corner.
        pad = 0.5 * self.r * (abs(c) + abs(s))
        reach = 0.32 + distance
        radius = math.ceil((math.hypot(reach, 0.17) + pad) / self.r) + 1
        i, j = self.cell(pose)
        yy, xx = np.ogrid[j - radius : j + radius + 1, i - radius : i + radius + 1]
        dx = self.origin[0] + (xx + 0.5) * self.r - x
        dy = self.origin[1] + (yy + 0.5) * self.r - y
        back = -dx * c - dy * s
        side = -dx * s + dy * c
        local_y, local_x = np.nonzero(
            (back >= -pad) & (back <= reach + pad) & (np.abs(side) <= 0.17 + pad)
        )
        rows = local_y + j - radius
        cols = local_x + i - radius
        if (
            not len(rows)
            or rows.min() < 0
            or cols.min() < 0
            or rows.max() >= self.h
            or cols.max() >= self.w
        ):
            return False
        clear = self.free[rows, cols]
        if compact and 0 <= distance <= .062 and not clear.all():
            # A 4 cm SLAM cell may straddle the extra lidar braking margin.
            # Sweep Nav2's padded width (.125 + .015 m) and the projecting
            # rear switch. Every intersecting cell counts, including corners.
            # Unknown space and user/temporary exclusions remain hard stops
            # throughout the larger corridor. RearView checks the full margin.
            cells = self.raw[rows, cols]
            if np.any((cells < 0) | self.forbidden[rows, cols]
                      | (self.grid[rows, cols] != cells)):
                return False
            swept = ((back[local_y, local_x] <= .27 + distance + pad)
                     & (np.abs(side[local_y, local_x]) <= .14 + pad))
            clear = clear[swept]
        return bool(clear.all()) and self.allowed(
            (x - distance * c, y - distance * s)
        )

    def destination(self, room, robot):
        """Choose a reachable cell in this polygon with space around the robot."""
        mask = Image.new("L", (self.w, self.h))
        ImageDraw.Draw(mask).polygon([self.cell(p) for p in room["points"]], fill=1)
        labels, _ = ndi.label(self.clearance >= 0.20)
        ys, xs = np.nonzero(labels)
        px, py = self.cell(robot)
        if len(xs):
            d = np.hypot(xs - px, ys - py)
            i = d.argmin()
            if d[i] * self.r <= 0.4:
                good = (labels == labels[ys[i], xs[i]]) & (np.asarray(mask) != 0)
                if good.any():
                    score = np.minimum(
                        self.clearance, ndi.distance_transform_edt(good) * self.r
                    )
                    y, x = np.unravel_index(score.argmax(), score.shape)
                    return self.world(x, y)
        raise ValueError("Нет доступной точки в комнате")

    def survey_goal(self, robot):
        """One short viewpoint change along a known corridor, without a final spin."""
        x, y, yaw = robot
        # A nearby leg may clear a straight translation but catch the rear
        # corner on an arc. Prefer a slightly farther view at the same yaw.
        for offset in (0, -.05, .05, -.10, .10, -.15, .15, -.20, .20, -.25, .25):
            a = yaw + offset
            c, s = math.cos(a), math.sin(a)
            for distance in (.32, .40, .48, .56, .64):
                goal = [x + distance * c, y + distance * s, a]
                i, j = self.cell(goal)
                if not self.valid(goal) or self.clearance[j, i] < 0.27:
                    continue
                # A fully observed enclosure has nothing to gain from a short move.
                n = math.ceil(0.40 / self.r)
                nearby = self.grid[max(0, j - n) : j + n + 1, max(0, i - n) : i + n + 1]
                if not np.any(nearby < 0):
                    continue
                # Looking backwards from the goal covers the entire translation
                # and the projecting rear of the robot at the starting pose.
                if self.rear_free(goal, distance) and all(
                    self.valid((x + t * c, y + t * s)) for t in np.linspace(0, distance, 1 + math.ceil(distance/.02))
                ):
                    return goal
        return None

    def openings(self):
        # Ignore isolated SLAM speckles and cracks narrower than the chassis.
        # Grow unknown cores *within* unknown cells, never across walls.
        unknown = self.grid < 0
        if not unknown.any():
            return np.zeros_like(unknown)
        core = ndi.distance_transform_edt(unknown) * self.r >= .16 - 1e-8
        deep = ndi.binary_dilation(core, np.ones((3, 3)), iterations=math.ceil(.32/self.r),
                                   mask=unknown)
        return self.free & ndi.binary_dilation(deep)

    def frontier(self, robot, exclude):
        goals = self.frontiers(robot, exclude)
        return goals[0] if goals else None

    def frontiers(self, robot, exclude):
        # Approach unknown space from reachable, observed floor with room to rotate.
        px, py = self.cell(robot)
        if not (0 <= px < self.w and 0 <= py < self.h and self.free[py, px]):
            return []
        # The nearest 21 cm component can be an isolated pocket by the dock.
        # Seed the search through observed floor locally, allowing half a cell
        # of quantization on Nav2's 18 cm radius. Nav2 still validates the path.
        clear = self.clearance >= 0.21
        radius = math.ceil(0.5 / self.r)
        window = np.s_[
            max(0, py - radius) : py + radius + 1,
            max(0, px - radius) : px + radius + 1,
        ]
        y, x = np.nonzero(self.clearance[window] >= max(0.16, 0.18 - self.r / 2) - 1e-8)
        if not len(x):
            return []
        y += window[0].start
        x += window[1].start
        d = np.hypot(x - px, y - py) * self.r
        i = d.argmin()
        if d[i] > 0.10:
            return []
        nearby = d <= 0.5
        clear[y[nearby], x[nearby]] = True
        labels, _ = ndi.label(clear)
        live = labels == labels[y[i], x[i]]
        edge = self.openings()
        groups, count = ndi.label(edge, np.ones((3, 3)))
        if not count:
            return []
        unknown_dist = ndi.distance_transform_edt(self.grid >= 0) * self.r
        # A doorway may be traversable straight ahead but too narrow to turn.
        # Reserve the rear corner swept by motion.blocked, half a grid cell
        # diagonal and the Nav2 goal tolerance before asking for a final yaw.
        turn_radius = math.hypot(0.27, 0.16) + self.r / math.sqrt(2) + 0.09
        candidates = (
            live
            & (self.clearance >= turn_radius)
            & (unknown_dist <= turn_radius + 0.16)
        )
        ys, xs = np.where(candidates)
        if not len(xs):
            return []
        # Estimate route cost on connected floor, not through walls. Final
        # footprint and heading feasibility belong to the Smac lattice planner.
        cost = self.travel_cost(live, y[i], x[i])
        available = np.hypot(xs - px, ys - py) * self.r >= .18
        for q in exclude:
            qx, qy = self.cell(q)
            available &= np.hypot(xs - qx, ys - qy) * self.r >= .32
        xs, ys = xs[available], ys[available]
        if not len(xs):
            return []
        viewpoints = cKDTree(np.column_stack((xs, ys)))
        choices = []
        for k, sl in enumerate(ndi.find_objects(groups), 1):
            gy, gx = np.where(groups[sl] == k)
            if len(gy) * self.r < .23:
                continue
            gy, gx = gy + sl[0].start, gx + sl[1].start
            # A doorway can be only a few cells at the end of a long edge.
            # Query every edge cell, then keep the best view per spatial tile.
            # Striding the row-major pixel list can skip that doorway entirely.
            tile = max(1, round(.48 / self.r))
            best = {}
            neighbors = viewpoints.query_ball_point(
                np.column_stack((gx, gy)), (turn_radius + .16) / self.r)
            for x0, y0, ids in zip(gx, gy, neighbors):
                if not ids:
                    continue
                near = np.asarray(ids)
                dist = np.hypot(xs[near] - x0, ys[near] - y0) * self.r
                scores = dist + .18 * cost[ys[near], xs[near]]
                j = scores.argmin()
                key = (x0 // tile, y0 // tile)
                pair = (scores[j], near[j])
                if key not in best or pair < best[key]:
                    best[key] = pair
            for _, idx in best.values():
                col, row = xs[idx], ys[idx]
                p = self.world(col, row)
                if math.dist(p, robot[:2]) < .18 or not self.allowed(p):
                    continue
                # A 360° lidar can see the edge without a last-minute U-turn.
                heading = math.atan2(p[1]-robot[1], p[0]-robot[0])
                turn = abs(math.remainder(heading - robot[2], math.tau))
                score = cost[row, col] + .18*turn - .48*min(2., len(gy)*self.r)
                choices.append((score, p + [heading]))
        goals = []
        for _, p in sorted(choices):
            if all(math.dist(p[:2], q[:2]) >= .32 for q in goals):
                goals.append(p)
                if len(goals) == 12:
                    break
        return goals

    def travel_cost(self, live, row, col):
        # Four-connected Dijkstra shares the same topology as ndi.label.
        ids = np.arange(live.size, dtype=np.int32).reshape(live.shape)
        h = ids[:, :-1][live[:, :-1] & live[:, 1:]]
        v = ids[:-1][live[:-1] & live[1:]]
        a, b = np.concatenate((h, v)), np.concatenate((h+1, v+self.w))
        gap = np.minimum(self.clearance.ravel()[a], self.clearance.ravel()[b])
        weights = self.r * (1 + 3 * np.maximum(0., .45 - gap))
        graph = csr_matrix((weights, (a, b)), shape=(live.size, live.size))
        return dijkstra(graph, directed=False, indices=ids[row, col]).reshape(live.shape)

    def rooms(self):
        # Split at narrow passages, assign remaining free cells to nearest room core.
        cores, _n = ndi.label(self.clearance > 0.62)
        ids = np.where(np.bincount(cores.ravel()) * self.r**2 >= 0.30)[0]
        ids = ids[ids != 0]
        if not len(ids):
            return []
        cores = np.where(np.isin(cores, ids), cores, 0)
        nearest = cores[
            tuple(
                ndi.distance_transform_edt(
                    cores == 0, return_distances=False, return_indices=True
                )
            )
        ]
        out = []
        for label in ids[:40]:
            region = (nearest == label) & self.free
            comp, _ = ndi.label(region)
            first = np.argwhere(cores == label)[0]
            region = comp == comp[tuple(first)]
            # Rough outlines only. A room never changes obstacle cells.
            from scipy.spatial import ConvexHull

            yy, xx = np.where(region & ~ndi.binary_erosion(region))
            if len(xx) < 4:
                continue
            points = np.stack((xx, yy), 1)
            hull = ConvexHull(points)
            vertices = [self.world(*points[i]) for i in hull.vertices]
            out.append(
                {
                    "kind": "room",
                    "name": "Комната " + str(len(out) + 1),
                    "points": vertices,
                    "yaw": 0.0,
                }
            )
        return out

    def image(self):
        gray = np.where(self.raw < 0, 125, np.where(self.raw >= 50, 0, 254)).astype(
            "uint8"
        )
        return Image.fromarray(gray[::-1])

    def png(self):
        stream = io.BytesIO()
        self.image().save(stream, format="PNG")
        return stream.getvalue()

    def save(self, directory):
        # Publish YAML last so a power cut cannot pair a new image with old coordinates.
        path = directory / ("floor-" + str(time.time_ns()) + ".pgm")
        stream = io.BytesIO()
        self.image().save(stream, format="PPM")
        atomic(path, stream.getvalue())
        x, y = self.origin
        text = f"""image: {path.name}
mode: trinary
resolution: {self.r}
origin: [{x}, {y}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.25
"""
        atomic(directory / "home.yaml", text.encode())
