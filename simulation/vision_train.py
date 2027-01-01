"""Train the passive floor segmentation model, entirely offline.

Run on the directory containing independent train/val/test mj_camera shards.
Only RGB is fed into the model. The robot needs only the exported ONNX.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CLASSES = ("floor", "obstacle", "carpet", "unknown")
THRESHOLD = .60
HEIGHT, WIDTH = 240, 320


def block(c_in, c_out, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, dilation, dilation=dilation,
                                   bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


class FloorNet(nn.Module):
    """Keep local edges alongside progressively wider context at 1/4 scale."""
    def __init__(self):
        super().__init__()
        self.edges = nn.Sequential(block(3, 16, 2), block(16, 24, 2), block(24, 24))
        self.near = nn.Sequential(block(24, 32, dilation=2), block(32, 32, dilation=3))
        self.far = nn.Sequential(block(32, 32, dilation=5), block(32, 32, dilation=8),
                                 block(32, 32, dilation=11))
        self.head = nn.Sequential(block(88, 24), nn.Conv2d(24, 4, 1))

    def forward(self, image):
        edges = self.edges(image)
        near = self.near(edges)
        return self.head(torch.cat((edges, near, self.far(near)), 1))


def load_split(directory, device):
    """Cache compact uint8 images on the training device. No frame decoding per epoch."""
    arrays = []
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            rgb, mask = shard["rgb"], shard["mask"]
        if (mask.shape != (len(rgb), HEIGHT, WIDTH) or rgb.shape != mask.shape + (3,)
                or rgb.dtype != np.uint8 or mask.dtype != np.uint8 or not len(rgb)
                or mask.max() >= len(CLASSES)):
            raise ValueError(f"Bad camera shard {path}")
        arrays.append((torch.from_numpy(rgb).to(device), torch.from_numpy(mask).to(device)))
    if not arrays:
        raise ValueError(f"No shards in {directory}")
    return tuple(torch.cat(items, 0) for items in zip(*arrays))


def batch(rgb, labels, indices, augment):
    image = rgb[indices].permute(0, 3, 1, 2).float().mul_(1 / 255)
    target = labels[indices]
    if augment:
        # A horizontal flip must also swap the labels. Camera roll is small.
        n = len(image)
        def rand(channels=1):
            return torch.rand(n, channels, 1, 1, device=image.device)
        flip = rand() < .5
        image = torch.where(flip, image.flip(3), image)
        target = torch.where(flip[:, 0], target.flip(2), target)
        # Exposure, white balance, saturation, sensor noise and defocus.
        gray = image.mean(1, keepdim=True)
        image = gray + (image - gray) * (rand() * 1.15 + .15)
        image = image * (.63 + .78 * rand()) * (.83 + rand(3) * .34) + .12 * (rand() - .5)
        image = torch.where(rand() < .25, F.avg_pool2d(image, 3, 1, 1, count_include_pad=False), image)
        image = (image + torch.randn_like(image) * (.023 * rand())).clamp_(0, 1)
    return image, target


def scores(matrix):
    true = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = matrix.diagonal()
    def by_class(values):
        return dict(zip(CLASSES, (round(v, 5) for v in values.tolist())))
    return dict(iou=by_class(tp / (true + predicted - tp).clamp(min=1)),
                precision=by_class(tp / predicted.clamp(min=1)),
                recall=by_class(tp / true.clamp(min=1)), confusion=matrix.tolist())


@torch.inference_mode()
def evaluate(model, split, size=32):
    model.eval()
    rgb, labels = split
    counts = torch.zeros(2, 16, device=rgb.device, dtype=torch.long)
    for indices in torch.arange(len(rgb), device=rgb.device).split(size):
        image, target = batch(rgb, labels, indices, False)
        logits = F.interpolate(model(image), (HEIGHT, WIDTH), mode="bilinear", align_corners=False)
        confidence, pred = logits.softmax(1).max(1)
        pred[confidence < THRESHOLD] = 3
        pairs = target.long() * 4 + pred
        # Report lower image separately. Large walls can hide poor performance
        # on low feet and cables in a whole-frame score.
        for i, patch in enumerate((pairs, pairs[:, HEIGHT // 2:])):
            counts[i] += torch.bincount(patch.reshape(-1), minlength=16)
    full, lower = (scores(c) for c in counts.view(2, 4, 4).cpu())
    return dict(samples=len(rgb), full=full, lower=lower)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args):
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("Positive epochs and batch size required")
    start = time.monotonic()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    model = FloorNet().to(device=device, memory_format=torch.channels_last)
    if args.init_from:
        previous = torch.load(args.init_from, map_location="cpu", weights_only=True)
        if previous["config"]["classes"] != list(CLASSES):
            raise ValueError("Incompatible checkpoint labels")
        model.load_state_dict(previous["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008 if args.init_from else .0025,
                                  weight_decay=.0002)
    rgb, labels = load_split(args.data / "train", device)
    validation = load_split(args.data / "val", device)
    config = dict(classes=list(CLASSES), threshold=THRESHOLD, train=len(rgb),
                  validation=len(validation[0]), seed=args.seed, batch=args.batch, epochs=args.epochs,
                  fine_tuned=bool(args.init_from),
                  parameters=sum(p.numel() for p in model.parameters()),
                  device=torch.cuda.get_device_name(device) if gpu else str(device))
    print(json.dumps(config), flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs * math.ceil(len(rgb) / args.batch), eta_min=.00008)
    weights = torch.tensor([1., 1.15, 1.65, 1.25], device=device)
    best = -1.
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(rgb), device=device).split(args.batch):
            image, target = batch(rgb, labels, indices, True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
                out_logits = model(image)
            logits = F.interpolate(out_logits.float(), (HEIGHT, WIDTH), mode="bilinear",
                                   align_corners=False)
            loss = F.cross_entropy(logits, target.long(), weight=weights, reduction="none")
            loss = .65 * loss.mean() + .35 * loss[:, HEIGHT // 2:].mean()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(indices)
        metrics = evaluate(model, validation)
        score = sum(metrics["lower"]["iou"][c] for c in CLASSES[:3]) / 3.
        row = dict(epoch=epoch, loss=round(total.item() / len(rgb), 5), score=round(score, 5),
                   elapsed=round(time.monotonic() - start, 1), **metrics)
        if not math.isfinite(row["loss"]):
            raise FloatingPointError("Non-finite training loss")
        if score > best:
            best = score
            save(out / "best.pt", dict(config=config, model=model.state_dict(), validation=row))
        with (out / "metrics.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        print(epoch, row["loss"], row["elapsed"], "lower IoU", metrics["lower"]["iou"], flush=True)
    state = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    report = dict(epoch=state["validation"]["epoch"],
                  **evaluate(model, load_split(args.data / "test", device)))
    if (args.data / "test-day").is_dir():
        report["daylight"] = evaluate(model, load_split(args.data / "test-day", device))
    (out / "test.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=95817)
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--device", default="cuda:0")
    train(parser.parse_args())
