"""Offline sampling of tight starts. No ROS, sockets or hardware."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "src/ecu/ros2_ws/src/robot_bringup"))
from apartment import Apartment
from robot_bringup.motion import ClearanceStep, SurveyTurn, blocked, project


def sample(path, count, rng):
    room = Apartment(path)
    f = room.floor
    rows, cols = np.where(room.access & (f.clearance < .36))
    if not len(rows):
        raise ValueError(f"No narrow sections in {path}")
    stats = dict(starts=0, pivots=0, nudges=0, held=0, interrupted=0, contacts=0)
    for _ in range(count * 10):
        if stats["starts"] >= count:
            break
        k = rng.integers(len(rows))
        pose = tuple(f.world(cols[k], rows[k])) + (rng.uniform(-math.pi, math.pi),)
        if room.collision(pose):
            continue
        room.pose = pose
        stats["starts"] += 1
        points = project(room.scan(), -math.pi, math.tau/454)
        step = ClearanceStep.choose(0., pose, f, pose, points, 1)
        if step:
            cmd = None
            for i in range(50):
                try:
                    cmd = step.command(.05*i, room.pose, f, room.pose, points)
                except ValueError as exc:
                    if "Путь впереди перекрыт" not in str(exc):
                        raise
                    cmd = None
                    stats["interrupted"] += 1
                    break
                if cmd == (0., 0.):
                    break
                room.advance(*cmd)
                points = project(room.scan(), -math.pi, math.tau/454)
            if room.contacts:
                raise RuntimeError(f"contact: {path}, {pose}")
            if cmd is None:
                continue
            stats["nudges"] += 1
        turn = SurveyTurn.choose(0., room.pose, points, step.direction if step else 1)
        if turn:
            for i in range(12):
                cmd = turn.command(.05*i, room.pose)
                if cmd == (0., 0.):
                    stats["pivots"] += 1
                    break
                if blocked(points, *cmd):
                    stats["interrupted"] += 1
                    break
                room.advance(*cmd)
                points = project(room.scan(), -math.pi, math.tau/454)
            else:
                raise RuntimeError("Pivot timed out")
        else:
            stats["held"] += 1
        if room.contacts:
            raise RuntimeError(f"contact: {path}, {pose}")
    assert stats["starts"] == count == stats["pivots"] + stats["held"] + stats["interrupted"]
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    for path in args.maps:
        print(json.dumps(dict(map=path.parent.name, **sample(path, args.count, rng))), flush=True)
