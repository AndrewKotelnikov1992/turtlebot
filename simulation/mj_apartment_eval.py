"""Offline evaluation of a local PPO controller on a private ROS map.

Example: python simulation/mj_apartment_eval.py home.yaml best.pt --count 12
Requires CPU MuJoCo, Torch, NumPy, SciPy, Pillow and PyYAML. No ROS or CUDA.
Each trial starts at one sampled pose. A connected free strip certifies a
short route exists. No path, shape labels, contacts or truth enter the actor.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "src/ecu/ros2_ws/src/robot_bringup"))
from apartment import Apartment
from mj_drive import Drive
from mj_ppo import load_policy
from mj_detour import Detour, FRAME
from mj_scene import BEAMS, Physics, TRACK
from robot_bringup.fusion import Fusion, compose, relative
from robot_bringup.motion import ZERO, blocked, coverage, project


DT = .1
N_RAYS = 96
BASE_DIM = N_RAYS + 9
# The CPU physics returns both -pi and +pi, GPU sectors are half-open.
SECTORS = np.floor(np.arange(BEAMS) * N_RAYS / (BEAMS - 1) + .5).astype(int) % N_RAYS


def pairs(floor, count, seed):
    """Sample reachable local tasks. Cap a four-neighbour route at 2.6 m."""
    if count < 1:
        raise ValueError("Expected a positive episode count")
    rng = np.random.default_rng(seed)
    # Furthest chassis corner (including rear switch), plus a cell half-
    # diagonal and half a route edge. The swept disk covers *all* headings.
    radius = math.hypot(.221, .125) + floor.r * (math.sqrt(.5) + .5)
    safe = floor.free & (floor.clearance > radius)
    starts = np.argwhere(safe)
    steps = math.floor(2.6 / floor.r)
    if not len(starts) or steps < 1:
        raise ValueError("No map cells with space for a full turn")
    index = np.zeros_like(safe)
    tasks = []
    for _ in range(max(100, 20 * count)):
        j, i = starts[rng.integers(len(starts))]
        index[j, i] = True
        reached = ndimage.binary_dilation(index, mask=safe, iterations=steps)
        index[j, i] = False
        rows, cols = np.nonzero(reached)
        length = floor.r * np.hypot(rows - j, cols - i)
        candidates = np.flatnonzero((length >= .55) & (length <= 2.))
        if not len(candidates):
            continue
        k = rng.choice(candidates)
        start = (*floor.world(i, j), rng.uniform(-math.pi, math.pi))
        goal = tuple(floor.world(cols[k], rows[k]))
        tasks.append((start, goal))
        if len(tasks) == count:
            return tasks
    raise ValueError("No adequate sample of local goals on a connected safe floor")


def observation(ranges, estimate, goal, cmd, speed, motion, noise):
    """Match mj_gpu.Navigation.observe, with pose and motion supplied by Fusion."""
    rays = np.full(N_RAYS, 6.)
    np.minimum.at(rays, SECTORS, np.where(np.isfinite(ranges) & (ranges >= .03), ranges, 6.))
    dx, dy = goal[0] - estimate[0], goal[1] - estimate[1]
    bearing = math.atan2(dy, dx) - estimate[2] + noise[-1] * .03
    distance = min(3., max(0., math.hypot(dx, dy) + noise[-2] * .02))
    aux = (math.cos(bearing), math.sin(bearing), distance * .5, cmd[0] * 5, cmd[1] * .7,
           speed[0] * 5, speed[1] * .7, motion[0] * 5 + noise[-3] * .16,
           motion[1] * .7 + noise[-4] * .08)
    return np.concatenate((np.maximum(0., 1. - rays / 2.), np.clip(aux, -2., 2.))).astype(np.float32)


def command(action, previous):
    """Training action map and slew limits. The full-scan shield runs afterwards."""
    a, b = np.clip(action, -1., 1.)
    v = (.04 + .14 * a) * (1. - min(1., max(0., (abs(b) - .55) / .35)))
    w = b * (1.35 if abs(v) < .01 else .70)
    v = previous[0] + max(-.035, min(.035, v - previous[0]))
    w = previous[1] + max(-.16, min(.16, w - previous[1]))
    return (0. if abs(v) < .01 else float(v), 0. if abs(w) < .08 else float(w))


class Controller:
    """Load weights without executing checkpoint objects. Reset history between trials."""

    def __init__(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.dim = state["obs_dim"]
        self.history = state["config"]["history"]
        self.steps = state["steps"]
        self.extra = None
        self.detour = self.imu = None
        if self.dim == FRAME:
            self.detour = Detour(1, "cpu")
            if state["config"]["env_json"].get("imu", False):
                from mj_virtual_imu import VirtualIMU
                self.imu = VirtualIMU(1, "cpu")
        if self.dim > BASE_DIM:
            from mj_evidence import Evidence
            self.extra = Evidence(1, "cpu")
        if self.dim < BASE_DIM or self.history < 1:
            raise ValueError("Unsupported observation or history size")
        self.policy = load_policy(state)

    @torch.inference_mode()
    def __call__(self, frame, reset):
        obs = torch.from_numpy(frame)[None]
        if self.extra is not None:
            obs = self.extra.augment(obs, torch.tensor([reset]))
        if self.detour is not None:
            mask = torch.tensor([reset])
            imu = self.imu.read(mask) if self.imu is not None else None
            obs = self.detour.update(obs, mask, imu)
        if obs.shape != (1, self.dim) or not torch.isfinite(obs).all():
            raise ValueError("Invalid observation or incompatible model")
        self.stack = (obs.repeat(1, self.history) if reset
                      else torch.cat((self.stack[:, self.dim:], obs), dim=1))
        action = self.policy(self.stack)
        if self.detour is not None:
            action = self.detour.action(action)
        return action[0].tolist()


def motor(cmd, speed, drive):
    """Randomised breakaway thresholds and L/R gain from the training plant."""
    threshold, gain, bias = drive
    def wheel(sign):
        offset = sign * TRACK / 2
        target = cmd[0] + offset * cmd[1]
        measured = speed[0] + offset * speed[1]
        minimum = threshold if abs(measured) < .009 else .007
        return 0. if abs(target) < minimum else target * (gain + sign * bias)

    left, right = wheel(-1), wheel(1)
    return (left + right) * .5, (right - left) / TRACK


def episode(engine, policy, start, goal, seed, drive="train", max_steps=200):
    """Only observations from simulated sensors and known initial pose drive the policy."""
    if drive not in ("train", "pid") or max_steps < 1:
        raise ValueError("Invalid drive or duration")
    rng = np.random.default_rng(seed)
    params = (rng.uniform(.015, .07), rng.uniform(.86, 1.1), rng.uniform(-.035, .035))
    delay = rng.random() < .28
    pid = Drive(int(rng.integers(55, 151)), int(rng.integers(10, 36)),
                int(rng.integers(3))) if drive == "pid" else None
    engine.reset(start)
    engine.imu = getattr(policy, "imu", None)
    if engine.imu is not None:
        engine.imu.seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
    fusion = Fusion()
    raw = estimate = start
    speed = cmd = feedback = ZERO
    path_m = 0.
    idle = hits = vetoes = slips = 0
    status = "timeout"
    distance = initial = math.dist(start[:2], goal)
    for tick in range(max_steps):
        t = tick * DT
        # The same noisy 455-beam scan feeds matching, the veto and the actor.
        ranges = engine.scan() + rng.uniform(-.007, .007, BEAMS)
        ranges[rng.random(BEAMS) < .012] = np.inf
        points = project(ranges, -math.pi, math.tau / (BEAMS - 1))
        fusion.wheel(t, raw)
        fusion.scan(t, points)
        slips += int(fusion.slipping)
        forward, _, angle = relative(estimate, fusion.pose)
        estimate = fusion.pose
        obs = observation(ranges, estimate, goal, cmd, speed, (forward / DT, angle / DT),
                          rng.uniform(-.5, .5, 4))
        action = policy(obs, tick == 0)
        if not all(map(math.isfinite, action)):
            status = "invalid"
            break
        request = command(action, cmd)
        veto = not coverage(points) or blocked(points, *request)
        vetoes += int(veto)
        previous, cmd = cmd, ZERO if veto else request
        before = engine.pose
        contacts_before = engine.contacts
        if pid is not None:
            if veto:
                pid.reset()  # cancel queued commands on a shield stop
            first = engine.advance(*pid.command(*cmd, feedback), DT / 2)
            feedback = engine.advance(*pid.command(*cmd, first), DT / 2)
            speed = tuple((a + b) * .5 for a, b in zip(first, feedback))
        else:
            delayed = previous if delay and not veto else cmd
            speed = engine.advance(*motor(delayed, speed, params), DT)
        pose = engine.pose
        q = engine.data.qpos
        if (not .012 <= q[2] <= .085 or q[4]**2 + q[5]**2 > .075
                or not np.isfinite(q).all() or not all(map(math.isfinite, speed))):
            status = "invalid"
            break
        dtheta = speed[1] * DT
        raw = compose(raw, (speed[0] * DT * math.cos(dtheta / 2),
                            speed[0] * DT * math.sin(dtheta / 2), dtheta))
        # Physics truth is for evaluation and termination only.
        distance = math.dist(pose[:2], goal)
        dx, dy, yaw = relative(before, pose)
        path_m += math.hypot(dx, dy)
        idle = idle + 1 if abs(dx) < .001 and abs(yaw) < .008 else 0
        hit = bool(engine.contact_kind or engine.contacts > contacts_before)
        hits += int(hit)
        if distance < .145 and not hit:
            status = "recovered" if hits else "success"
            break
        if idle >= 24 or hits >= 8:
            status = "stuck"
            break
    return dict(status=status, steps=tick + 1, shield=vetoes, contacts=int(engine.contacts),
                hit_frames=hits, slip_frames=slips, initial_m=round(initial, 4),
                final_m=round(distance, 4), path_m=round(path_m, 4))


def evaluate(apartment, policy, count, seed, drive="train", max_steps=200, records=None):
    starts = pairs(apartment.floor, count, seed)
    engine = Physics(apartment.floor)
    counts = Counter()
    collisions = shield = total = 0
    for i, (start, goal) in enumerate(starts):
        row = episode(engine, policy, start, goal, [seed, i, 101], drive, max_steps)
        counts[row["status"]] += 1
        collisions += int(row["hit_frames"] > 0)
        shield += row["shield"]
        total += row["steps"]
        if records is not None:
            print(json.dumps(dict(case=i, **row), allow_nan=False), file=records, flush=True)
    return dict(seed=seed, episodes=count, drive=drive, max_steps=max_steps,
                **{k: counts[k] for k in ("success", "recovered", "stuck", "timeout", "invalid")},
                collision=collisions, shield_frames=shield, frames=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drive", choices=("train", "pid"), default="train")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--records", type=Path, help="Fresh local JSONL file of per-episode metrics")
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0 or args.max_steps < 1:
        parser.error("Use positive episode and step counts and a nonnegative seed")
    torch.set_num_threads(1)
    apartment = Apartment(args.map)
    policy = Controller(args.checkpoint)
    if args.records:
        with args.records.open("x") as stream:
            result = evaluate(apartment, policy, args.count, args.seed, args.drive, args.max_steps, stream)
    else:
        result = evaluate(apartment, policy, args.count, args.seed, args.drive, args.max_steps)
    print(json.dumps(dict(checkpoint_steps=policy.steps, **result), allow_nan=False))


if __name__ == "__main__":
    main()
