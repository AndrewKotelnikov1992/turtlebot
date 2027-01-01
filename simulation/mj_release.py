"""Offline Monte Carlo control experiment for a *single* 30 mm retreat.

This starts after the exit planner has selected the manoeuvre. No Nav2, ROS
or real actuators. The policy sees coarse wheel/odometry observations only.
Lidar, rate limits and watchdogs retain the final say over every command.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from mj_batch import Apartment, DT, Floor, Physics, Probe, Retreat, ZERO, blocked, coverage, limited
from mj_drive import Drive


CAPS = (.040, .055, .075)  # m/s, before the common acceleration and lookahead limits
ORIGIN = (0., 0., 0.)
MODES = ("fixed", "launch", "bounded", "profile", "learned")


class Policy:
    """First-visit Monte Carlo control with an epsilon-greedy behaviour policy."""

    def __init__(self):
        self.q = defaultdict(lambda: np.zeros(len(CAPS)))
        self.n = Counter()

    def choose(self, state, rng=None, epsilon=0.):
        if rng is not None and rng.random() < epsilon:
            return int(rng.integers(len(CAPS)))
        return int(np.argmax(self.q.get(state, (0., 0., 0.))))

    def update(self, history, reward):
        for pair in dict.fromkeys(history):
            state, action = pair
            self.n[pair] += 1
            q = self.q[state]
            q[action] += (reward - q[action]) / self.n[pair]


def room():
    grid = np.zeros((72, 80), dtype=np.int8)
    grid[[0, -1], :] = grid[:, [0, -1]] = 100
    grid[12:22, 23:25] = 100
    return Floor(grid, .04, [-1.6, -1.4], [])


def episode(engine, start, drive, mode, policy=None, rng=None, epsilon=0.):
    engine.reset(start)
    drive.reset()
    probe = Probe(engine.floor, start)
    probe.observe(0, ZERO, engine.scan())
    attempt = Retreat(0., start, None, None, visible=True)
    attempt.start, attempt.start_scan = start, probe.points.copy()
    attempt.release, attempt.distance, attempt.speed = .030, .042, CAPS[0]
    history = []
    tick = 0
    peak = 0.
    effort = 0.
    cmd = ZERO
    x, y, a = engine.pose

    def advance(command):
        nonlocal tick, peak, effort
        applied = drive.command(*command, probe.speed, DT)
        feedback = engine.advance(*applied, DT)
        tick += 1
        probe.observe(tick, feedback, engine.scan() if tick % 2 == 0 else None)
        effort += abs(command[0]) * DT
        # These measurements are only used by the evaluator, never for actions.
        xx, yy, _ = engine.pose
        peak = max(peak, (x-xx)*math.cos(a) + (y-yy)*math.sin(a))

    while True:
        try:
            remaining = attempt.remaining(probe.time, probe.pose)
        except ValueError:
            status = "limit"
            break
        if not (coverage(probe.points) and engine.floor.allowed(probe.pose)
                and engine.floor.rear_free(probe.pose, remaining, compact=True)
                and probe.rear.status(probe.time, remaining)):
            status = "rear_guard"
            break
        if probe.fusion.slipping:
            status = "slip"
            break
        if attempt.complete(remaining):
            status = "settling"
            break
        travel = attempt.distance - remaining
        if mode == "fixed":
            cap = attempt.speed
        elif mode == "launch":
            cap = CAPS[-1] if travel < .004 else attempt.speed
        elif mode == "profile":
            # Two-stage rule suggested by inspecting the first training run.
            cap = CAPS[-1] if tick < 4 else CAPS[1]
        elif mode == "bounded":
            cap = CAPS[-1]
        elif mode == "learned":
            # Make one decision every 200 ms. Recheck safety at 20 Hz.
            if tick % 4 == 0:
                state = (int(travel >= .004) + int(travel >= .020),
                         int(abs(probe.speed[0]) > .01), min(3, tick // 4))
                action = policy.choose(state, rng, epsilon)
                history.append((state, action))
                cap = CAPS[action]
        else:
            raise ValueError(mode)
        cmd = limited(cmd, (-min(cap, remaining / .55), 0.), DT)
        if blocked(probe.points, *cmd):
            status = "lidar_guard"
            break
        if attempt.progress.stalled(probe.time, cmd, probe.pose, probe.speed):
            status = "stall"
            break
        advance(cmd)

    stop = tick
    # STOP travels through the same command queue. Evaluate the settling
    # distance too, and take a fresh scan after the last delayed command.
    for _ in range(drive.delay_steps + 10):
        advance(ZERO)
    if tick % 2:
        advance(ZERO)
    xx, yy, _ = engine.pose
    final = (x-xx)*math.cos(a) + (y-yy)*math.sin(a)
    if engine.contacts:
        status = "contact"
    elif peak > attempt.distance:
        status = "overrun"
    elif status == "settling":
        confirmed = attempt.scan_confirms_reverse(probe.points)
        status = "ok" if confirmed and final >= attempt.release - .006 else "unconfirmed"
    score = {"ok": 1., "contact": -4., "overrun": -4.}.get(status, -1.)
    reward = score - .05 * stop * DT - 2 * effort
    return dict(status=status, stop_s=stop*DT, peak_mm=peak*1000,
                final_mm=final*1000, reward=reward), history


def sample(rng):
    return dict(start_pwm=int(rng.integers(55, 151)), rolling_pwm=int(rng.integers(10, 36)),
                delay_steps=int(rng.integers(3)))


def compare(seed, train, count, floor, start, records=None):
    training, testing = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    learner = Policy()
    synthetic = room()
    engines = [Physics(synthetic, grip=g) for g in (.55, .8, 1.05)]
    for i in range(train):
        engine = engines[i % len(engines)]
        run, history = episode(engine, ORIGIN, Drive(**sample(training)), "learned", learner,
                               training, epsilon=.6 - .5*i/train)
        learner.update(history, run["reward"])

    engines = [Physics(floor, grip=g) for g in (.6, .85, 1.)]
    totals = {name: Counter() for name in MODES}
    for i in range(count):
        engine = engines[i % len(engines)]
        params = sample(testing)
        for name in totals:
            result, _ = episode(engine, start, Drive(**params), name, learner)
            totals[name][result["status"]] += 1
            if records is not None:
                print(json.dumps(dict(case=i, grip=engine.grip, **params, mode=name, **result)),
                      file=records)
    return dict(seed=seed, training=train, paired_cases=count, results=totals,
                learned_caps_mm_s={str(s): round(CAPS[learner.choose(s)] * 1000)
                                   for s in sorted(learner.q)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "YAW"))
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--records", type=argparse.FileType("x"))
    args = parser.parse_args()
    if args.train < 1 or args.count < 1 or bool(args.map) != bool(args.start):
        parser.error("Use positive counts and specify --map and --start together")
    start = tuple(args.start or ORIGIN)
    floor = Apartment(args.map, start).floor if args.map else room()
    print(json.dumps(compare(args.seed, args.train, args.count, floor, start, args.records),
                     indent=2))


if __name__ == "__main__":
    main()
