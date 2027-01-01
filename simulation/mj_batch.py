"""Reproducible, sensor-driven contact probes. No ROS, sockets or hardware.

These short trials isolate the approach, stop, release and first leg of a
detour. Replay the exported scene with Nav2 for a full exploration episode.
"""
import argparse
from collections import Counter
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "src/ecu/ros2_ws/src/robot_bringup"))
from apartment import Apartment
from mj_scene import Physics
from robot_bringup.floor import ContactMemory, Exploration, Floor
from robot_bringup.fusion import Fusion, compose
from robot_bringup.motion import (
    ZERO, Progress, RearView, Retreat, SurveyTurn, blocked, coverage, limited,
    offset_pose, project,
)

DT = .05
KINDS = ("clear", "leg", "bar", "carpet", "mirror", "slippery")


def scenario(start, kind, rng):
    """Use axle-relative metres. Vary approach distance, offset, incidence and grip."""
    scene = dict(start=list(start), grip=rng.uniform(.55, 1.05), obstacles=[])
    if kind == "clear":
        return scene
    x = rng.uniform(.32, .43)
    y = rng.uniform(-.05, .05)
    yaw = rng.uniform(-.10, .10)
    if kind == "leg":
        shape = dict(width=rng.uniform(.025, .055))
        y = rng.uniform(-.13, .13)
    elif kind == "bar":
        shape = dict(width=.045, depth=.28, height=.035)
    elif kind in ("mirror", "blind_mirror"):
        shape = dict(width=.015, depth=.55, dropout=.5,
                     reflect=.5 if kind == "blind_mirror" else .45,
                     seed=int(rng.integers(2**31)))
        kind = "mirror"
        yaw *= 2
    elif kind == "carpet":
        shape = dict(width=.20, depth=.14, height=.010)
        x += .10
    elif kind == "slippery":
        shape = dict(width=.35, depth=.35, grip=.02)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    px, py, angle = compose(start, (x, y, yaw))
    scene["obstacles"].append(dict(kind=kind, x=px, y=py, yaw=angle, **shape))
    return scene


class Probe:
    """Closed loop over wheel packets and LD19 only. Ground truth stays in run()."""

    def __init__(self, floor, start):
        self.floor = floor
        self.fusion = Fusion()
        self.raw = tuple(start)
        self.fusion.wheel(0., self.raw)
        self.rear = RearView()
        self.explore = Exploration()
        self.explore.remember(start)
        self.time = 0.
        self.cmd = self.speed = ZERO
        self.cause = "none"
        self.retreat = 0.
        self.confirmed = False
        self.phase = "approach"

    @property
    def pose(self):
        return self.fusion.pose

    def observe(self, tick, speed, ranges):
        self.time = tick * DT
        self.speed = speed
        v, w = speed
        if tick:
            a = w * DT
            self.raw = compose(self.raw, (v * DT * math.cos(a/2), v * DT * math.sin(a/2), a))
            self.fusion.wheel(self.time, self.raw)
        if ranges is not None:
            self.points = project(ranges, -math.pi, math.tau / (len(ranges) - 1))
            self.fusion.scan(self.time, self.points)
            self.rear.add(self.time, self.pose, self.points)

    def settle(self):
        for _ in range(8):
            yield ZERO

    def forward(self, distance):
        begin = self.pose
        progress = Progress()
        for _ in range(110):
            if not coverage(self.points):
                return "scan_loss"
            if self.fusion.slipping:
                return "slip"
            if math.dist(begin[:2], self.pose[:2]) >= distance:
                return "advanced"
            cmd = limited(self.cmd, (.18, 0.), DT)
            if blocked(self.floor.with_contacts(self.points, self.pose), *cmd):
                return "guard"
            if progress.stalled(self.time, cmd, self.pose, self.speed):
                return "stall"
            self.explore.remember(self.pose)
            yield cmd
        return "timeout"

    def clear(self, distance):
        if not self.floor.allowed(self.pose) or not self.floor.rear_free(self.pose, distance):
            return False
        return self.rear.status(self.time, distance)

    def release(self, goal, contact):
        if contact:
            memory = ContactMemory()
            memory.add(self.time, self.pose)
            f = self.floor
            self.floor = Floor(f.raw, f.r, f.origin, [], contacts=memory.polygons)
        self.phase = "retreat"
        r = Retreat(self.time, self.pose, goal, None, contact=contact)
        if not r.select_distance(self.explore.straight_back(self.pose), self.clear):
            return "rear_blocked"
        self.retreat = r.release
        r.start, r.start_scan = self.pose, self.points.copy()
        while True:
            try:
                remaining = r.remaining(self.time, self.pose)
            except ValueError:
                return "reverse_failed"
            cmd = limited(self.cmd, (-r.command_speed(remaining), 0.), DT)
            if not self.clear(remaining) or blocked(self.points, *cmd):
                return "rear_blocked"
            if r.complete(remaining):
                break
            if r.progress.stalled(self.time, cmd, self.pose, self.speed):
                return "reverse_stall"
            yield cmd
        yield from self.settle()
        self.confirmed = r.scan_confirms_reverse(self.points)
        if not self.confirmed:
            return "unconfirmed"
        return None

    def commands(self):
        goal = offset_pose(self.pose, .5)
        self.cause = yield from self.forward(.5)
        if self.cause == "advanced":
            return "clear"
        if self.cause not in ("stall", "slip", "guard"):
            return self.cause
        self.phase = "stop"
        yield from self.settle()
        # A visible leg triggers normal reverse. Only a physical stall or slip
        # adds a temporary patch and may use the longer recorded approach.
        failed = yield from self.release(goal, self.cause != "guard")
        if failed:
            return failed
        self.explore.record(goal, False)
        choices = self.explore.maneuvers(self.pose)
        points = self.floor.with_contacts(self.points, self.pose)
        direction = Retreat.after_contact(points, choices)
        if direction is None:
            return "no_turn"
        # This probe substitutes a short lateral leg for the Nav2 planner.
        # Check each half-radian sweep and each command against fresh points.
        self.phase = "turn"
        for _ in range(3):
            points = self.floor.with_contacts(self.points, self.pose)
            if not direction:
                direction = next((d for d in choices if d and SurveyTurn.full_sweep(points, d)), None)
            if not direction or not coverage(self.points) or not SurveyTurn.full_sweep(points, direction):
                return "no_turn"
            turn = SurveyTurn(self.time, self.pose, direction)
            while True:
                try:
                    cmd = limited(self.cmd, turn.command(self.time, self.pose), DT)
                except ValueError:
                    return "turn_failed"
                if cmd == ZERO:
                    break
                if (not coverage(self.points) or self.fusion.slipping
                        or blocked(self.floor.with_contacts(self.points, self.pose), *cmd)):
                    return "turn_blocked"
                yield cmd
            yield from self.settle()
        self.phase = "detour"
        result = yield from self.forward(.20)
        return "resumed" if result == "advanced" else "detour_" + result


def run(floor, scene):
    engine = Physics(floor, obstacles=scene.get("obstacles", []), grip=scene.get("grip", .8))
    engine.reset(scene["start"])
    probe = Probe(floor, scene["start"])
    commands = probe.commands()
    speed = ZERO
    ticks = 0
    start = previous = engine.pose[:2]
    stopped = detour = None
    travel = wheel = rays = 0
    outcome = "timeout"
    for tick in range(401):
        ranges = None
        if tick % 2 == 0:
            ranges = engine.scan()
            rays += int(engine.mirror_hits.sum())
        probe.observe(tick, speed, ranges)
        try:
            cmd = next(commands)
        except StopIteration as end:
            outcome = end.value
            break
        if stopped is None and probe.phase == "stop":
            stopped = previous
        if detour is None and probe.phase == "detour":
            detour = previous
        probe.cmd = cmd
        speed = engine.advance(*cmd, DT)
        wheel += abs(speed[0]) * DT
        current = engine.pose[:2]
        travel += math.dist(previous, current)
        previous = current
        ticks += 1
    # A claim of forward motion must be independently supported by physics.
    if engine.contacts > 1:
        outcome = "repeat_contact"
    elif engine.contacts and engine.last_contact_kind not in ("bar", "carpet"):
        outcome = "collision"
    elif outcome == "clear" and (engine.contacts or math.dist(start, previous) < .45):
        outcome = "missed_obstacle" if engine.contacts else "false_progress"
    elif outcome == "resumed":
        if engine.contact_kind:
            outcome = "still_in_contact"
        elif detour is None or math.dist(detour, previous) < .15:
            outcome = "false_progress"
    return dict(cause=probe.cause, outcome=outcome, seconds=round(ticks*DT, 2),
                contacts=engine.contacts, last_contact=engine.last_contact_kind,
                approach_m=round(math.dist(start, stopped or previous), 4),
                metres=round(travel, 4), wheel_m=round(wheel, 4),
                pose_error_m=round(math.dist(probe.pose[:2], previous), 4),
                retreat_m=probe.retreat, reverse_confirmed=bool(probe.confirmed),
                mirror_rays=rays)


def trial(room, seed, index, kinds):
    rng = np.random.default_rng([seed, index])
    kind = kinds[index % len(kinds)]
    f = room.floor
    # Room for the generated obstacle as well as a clear control approach.
    rows, cols = np.where(room.access & (f.clearance >= .65))
    if not len(rows):
        raise ValueError("No starts with 65 cm clearance for obstacle injection")
    k = rng.integers(len(rows))
    start = f.world(cols[k], rows[k]) + [rng.uniform(-math.pi, math.pi)]
    scene = scenario(start, kind, rng)
    return dict(id=index, seed=seed, kind=kind, scenario=scene, **run(f, scene))


def _init(path, seed, kinds):
    global _room, _seed, _kinds
    _room, _seed, _kinds = Apartment(path), seed, kinds


def _worker(index):
    return trial(_room, _seed, index, _kinds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--kinds", nargs="+", choices=(*KINDS, "blind_mirror"), default=KINDS)
    args = parser.parse_args()
    if min(args.count, args.workers) < 1 or min(args.seed, args.first) < 0:
        parser.error("count and workers must be positive, seed and first nonnegative")
    room = Apartment(args.map)
    if not np.any(room.access & (room.floor.clearance >= .65)):
        parser.error("No starts with 65 cm clearance for obstacle injection")
    totals = {kind: Counter() for kind in args.kinds}
    indices = range(args.first, args.first + args.count)
    with get_context("spawn").Pool(args.workers, _init, (args.map, args.seed, args.kinds)) as pool:
        for record in pool.imap(_worker, indices):
            print(json.dumps(record, allow_nan=False), flush=True)
            totals[record["kind"]][record["outcome"]] += 1
    print(json.dumps(totals, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
