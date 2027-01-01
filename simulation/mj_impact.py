"""Offline left/right inference benchmark for a straight collision with a low foot.

Each quartet has identical drive parameters: left and right mirror images,
a central collision, and no obstacle. First contact provides the time origin
ONLY for the aligned tables. The separate online replay detects a stall
without access to the timing flags. The clear control uses the left run's
time origin. grid_100ms uses the fixed 10 Hz ENC reporting grid. Other
windows start on the contact-containing 50 ms packet or immediately after
it. Positive y and increasing yaw point left. Body yaw is perfect
simulation truth, an optimistic surrogate for an integrated gyroscope.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from mj_gpu_physics import Physics, RADIUS, TICKS, TRACK


DT = .05
PITCH = math.tau * RADIUS / TICKS
FOOT = (.015, .012, .0175)  # 35 mm high, below the LD19 scan plane
NAMES = ("left", "right", "center", "clear")
WINDOWS = {"impact_50ms": (0, 1), "next_50ms": (1, 1), "impact_100ms": (0, 2),
           "grid_100ms": (0, 2)}


def scenarios(count, seed):
    if count < 4 or count % 4:
        raise ValueError("count must be a positive multiple of four")
    rng = np.random.default_rng(seed)
    n = count // 4
    speed = rng.uniform(.08, .28, n).repeat(4)
    grip = rng.uniform(.25, 1.05, n).repeat(4)
    separation = speed * rng.uniform(.45, .75, n).repeat(4)
    offset = rng.uniform(.025, .113, n).repeat(4)
    label = np.tile([1, -1, 0, 0], n)
    arm = np.tile(np.arange(4), n)
    boxes = np.empty((count, 1, 5), np.float32)
    boxes[:, 0, 0] = .039 + FOOT[0] + separation  # chassis front relative to axle
    boxes[:, 0, 1] = offset * label
    boxes[:, 0, 2:4] = FOOT[:2]
    boxes[:, 0, 4] = np.where(arm == 3, 0, 2)
    return dict(speed=speed, grip=grip, offset=offset, label=label, arm=arm, boxes=boxes)


@torch.no_grad()
def simulate(scene, device):
    n = len(scene["label"])
    engine = Physics(n, [FOOT], device=device, dt=DT)
    poses = torch.zeros((n, 3), device=device)
    command = torch.zeros((n, 2), device=device)
    command[:, 0] = torch.as_tensor(scene["speed"], dtype=torch.float32, device=device)
    engine.reset(torch.ones(n, dtype=torch.bool, device=device), poses,
                 torch.as_tensor(scene["boxes"], device=device),
                 torch.as_tensor(scene["grip"], dtype=torch.float32, device=device))
    series = []
    # Fixed simulated drive command throughout. Do not select commands or
    # estimate side from privileged contact locations, forces or labels.
    for _ in range(30):
        pose, speed = engine.step(command)
        series.append(torch.stack((pose[:, 2], speed[:, 0], speed[:, 1],
                                   engine.contacts, engine.fallen, pose[:, 0], pose[:, 1]), -1))
    return torch.stack(series, 1).cpu().numpy().astype(float)


def align(samples):
    """Match controls to the first left-side impact. Drop incomplete quartets."""
    hit = samples[:, :, 3].astype(bool)
    first = hit.argmax(axis=1)
    first[3::4] = first[::4]
    valid = (first >= 2) & (first + 1 < samples.shape[1])
    valid &= hit.any(axis=1) == (np.arange(len(hit)) % 4 != 3)
    valid &= np.isfinite(samples).all(axis=(1, 2)) & ~samples[:, :, 4].astype(bool).any(axis=1)
    valid = valid.reshape(-1, 4).all(axis=1).repeat(4)
    return first, valid


def signals(samples, first, offset, width):
    """Use only heading and quantised encoder odometry, given packet indices.

    The wheel features are rate drops (before minus after) in mm/s. Each
    velocity packet is decoded back to integer increments before comparison.
    The gyro proxy integrates actual yaw over exactly the post window.
    """
    yaw, v, w = (samples[:, :, i] for i in range(3))
    ticks = np.rint(np.stack((v - w*TRACK/2, v + w*TRACK/2), -1) * DT / PITCH)
    row = np.arange(len(first))[:, None]
    pre = first[:, None] + np.arange(-width, 0)
    post = first[:, None] + offset + np.arange(width)
    before = ticks[row, pre].sum(1)
    after = ticks[row, post].sum(1)
    drop = before - after
    measured = np.diff(np.unwrap(yaw, axis=1), axis=1, prepend=0.)
    actual = measured[row, post].sum(1)
    expected = (after[:, 1] - after[:, 0]) * PITCH / TRACK
    return dict(left_drop_mm_s=drop[:, 0] * (1000*PITCH/(width*DT)),
                right_drop_mm_s=drop[:, 1] * (1000*PITCH/(width*DT)),
                drop_diff_ticks=drop[:, 0] - drop[:, 1],
                body_yaw_deg=np.degrees(actual), encoder_yaw_deg=np.degrees(expected),
                yaw_residual_deg=np.degrees(actual - expected))


def decide(values, threshold):
    """+1 left, -1 right and 0 no decision. Exact ties always abstain."""
    return np.where(np.abs(values) > threshold, np.sign(values), 0).astype(int)


def score(pred, label):
    n = len(pred)
    correct = int(((pred != 0) & (pred == label)).sum())
    wrong = int(((pred != 0) & (pred != label)).sum())
    claimed = correct + wrong
    return dict(n=n, correct=correct, wrong=wrong, abstain=n-claimed,
                left=int((pred > 0).sum()), right=int((pred < 0).sum()),
                correct_of_all=round(correct/n, 4) if n else None,
                accuracy_if_decided=round(correct/claimed, 4) if claimed else None)


def replay_online(speed, observations, seed=173):
    """Run the same evidence extractor as the learner, without hit labels.

    Inputs are the command and sequential yaw, encoder v/w, x/y samples.
    Pose differences are a noisy scan-motion proxy, as in GPU training.
    """
    from mj_evidence import Evidence

    n = len(speed)
    est = Evidence(n, "cpu")
    rng = np.random.default_rng(seed)
    obs = torch.zeros(n, 105)
    est.augment(obs, torch.ones(n, dtype=torch.bool))
    keep = torch.zeros(n, dtype=torch.bool)
    obs[:, 99] = torch.as_tensor(5*speed)
    start = np.zeros((n, 3))
    out = []
    for t in range(1, observations.shape[1], 2):
        window = observations[:, t-1:t+1]
        yaw, _, _, x, y = window[:, -1].T
        a, px, py = start.T
        dx = np.cos(a)*(x-px) + np.sin(a)*(y-py)
        turn = np.arctan2(np.sin(yaw-a), np.cos(yaw-a))
        noise = rng.uniform(-1, 1, (n, 2))
        obs[:, 101] = torch.as_tensor(5*window[:, :, 1].mean(1))
        obs[:, 102] = torch.as_tensor(.7*window[:, :, 2].mean(1))
        obs[:, 103] = torch.as_tensor(5*dx/(2*DT)+noise[:, 0]*.08)
        obs[:, 104] = torch.as_tensor(.7*turn/(2*DT)+noise[:, 1]*.04)
        out.append(est.augment(obs, keep)[:, -2:].numpy())
        start = np.stack((yaw, x, y), 1)
    return np.stack(out, axis=1)


def online_scores(scene, samples):
    # The detector receives neither the time nor the location of collision.
    results = replay_online(scene["speed"], samples[:, :, [0, 1, 2, 5, 6]])
    alarms = results[:, :, 0] > .99
    fired = alarms.any(1)
    index = alarms.argmax(1)
    hit = samples[:, :, 3].astype(bool)
    dt = index - hit.argmax(1)//2
    timely = fired & hit.any(1) & (dt >= 0) & (dt <= 2)
    prediction = np.where(timely, np.sign(results[np.arange(len(samples)), index, 1]), 0)
    groups = {"sides": scene["label"] != 0, "center": scene["arm"] == 2,
              "clear": scene["arm"] == 3}
    return {name: dict(score(prediction[mask], scene["label"][mask]),
                       alarm=int(fired[mask].sum()), timely=int(timely[mask].sum()),
                       early=int((fired & hit.any(1) & (dt < 0) & mask).sum()))
            for name, mask in groups.items()}


def evaluate(scene, samples, threshold, records=None):
    first, valid = align(samples)
    if not valid.any():
        raise ValueError("No complete quartets. Check the collision model and timing.")
    raw = samples[valid]
    first = first[valid]
    label, arm = scene["label"][valid], scene["arm"][valid]
    summary = dict(valid_quartets=int(valid.sum()//4), excluded_quartets=int((~valid).sum()//4),
                   dt_s=DT, gyro_deadband_deg=threshold, tick_mm=1000*PITCH,
                   alignment="first contact packet, clear uses paired left contact time",
                   impact_is_known=True, gyro_is_ideal=True, windows={})
    if samples.shape[-1] == 7:
        summary["online"] = online_scores(scene, samples)
    idx = np.flatnonzero(valid)
    side = label != 0
    groups = {"sides": side, "left": arm == 0, "right": arm == 1,
              "center": arm == 2, "clear": arm == 3}
    for key, threshold_value in (("speed", .18), ("grip", .65), ("offset", .069)):
        low = scene[key][valid] < threshold_value
        groups[f"{key}_lt_{threshold_value}"] = side & low
        groups[f"{key}_ge_{threshold_value}"] = side & ~low
    for name, (offset, width) in WINDOWS.items():
        # A fixed-rate host telemetry packet can contain the hit in either
        # half. Avoid quietly choosing the best possible phase for that case.
        anchor = first - (first % 2) if name == "grid_100ms" else first
        data = signals(raw, anchor, offset, width)
        predictions = {"wheel": decide(data["drop_diff_ticks"], 0),
                       "yaw_residual": decide(data["yaw_residual_deg"], threshold),
                       "body_yaw": decide(data["body_yaw_deg"], threshold)}
        per_method = {}
        for method, pred in predictions.items():
            per_method[method] = {key: score(pred[mask], label[mask])
                                  for key, mask in groups.items()}
        summary["windows"][name] = per_method
        if records is not None:
            for j, i in enumerate(idx):
                row = dict(case=int(i//4), arm=NAMES[arm[j]], window=name,
                           packet=int(first[j]), window_start=int(anchor[j]+offset),
                           speed_m_s=scene["speed"][i],
                           grip=scene["grip"][i], y_m=float(scene["boxes"][i, 0, 1]))
                row.update({k: float(a[j]) for k, a in data.items()})
                row.update({k+"_decision": int(a[j]) for k, a in predictions.items()})
                print(json.dumps(row, allow_nan=False), file=records)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=2048, help="total worlds, multiple of 4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--yaw-threshold-deg", type=float, default=.2)
    parser.add_argument("--records", type=Path, help="new file for per-run JSONL records")
    parser.add_argument("--output", type=Path, help="new file for full JSON summary")
    args = parser.parse_args()
    if args.count < 4 or args.count % 4 or args.seed < 0:
        parser.error("Use a positive multiple of 4 for --count and nonnegative --seed")
    if not math.isfinite(args.yaw_threshold_deg) or args.yaw_threshold_deg < 0:
        parser.error("Use a finite nonnegative yaw threshold")
    scene = scenarios(args.count, args.seed)
    samples = simulate(scene, args.device)
    if args.records:
        with args.records.open("x") as out:
            summary = evaluate(scene, samples, args.yaw_threshold_deg, out)
    else:
        summary = evaluate(scene, samples, args.yaw_threshold_deg)
    summary.update(count=args.count, seed=args.seed, device=args.device)
    if args.output:
        with args.output.open("x") as out:
            json.dump(summary, out, indent=2, allow_nan=False)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
