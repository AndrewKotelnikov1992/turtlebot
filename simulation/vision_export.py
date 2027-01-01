"""Export an offline FloorNet checkpoint and verify it through OpenCV DNN."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch

from vision_train import CLASSES, HEIGHT, WIDTH, FloorNet


def export(checkpoint, output, examples):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["config"]["classes"] != list(CLASSES):
        raise ValueError("Class order does not match the preview")
    model = FloorNet().eval()
    model.load_state_dict(state["model"])
    sample = torch.zeros(1, 3, HEIGHT, WIDTH)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        root = Path(temp)
        path = root / "floor-v1.onnx"
        torch.onnx.export(model, sample, str(path), dynamo=False, opset_version=11,
                          input_names=["rgb"], output_names=["logits"])
        onnx.checker.check_model(str(path))
        net = cv2.dnn.readNetFromONNX(str(path))
        for i, (filename, index) in enumerate(examples):
            with np.load(filename, allow_pickle=False) as shard:
                # Only expose the RGB sample. Never ship a reference mask as a prediction.
                frame = shard["rgb"][int(index)]
            dest = root / f"sample-{i}.jpg"
            if frame.shape != (HEIGHT, WIDTH, 3) or not cv2.imwrite(str(dest), frame[..., ::-1]):
                raise ValueError("Invalid sample")
            blob = cv2.dnn.blobFromImage(cv2.imread(str(dest)), 1. / 255, swapRB=True)
            net.setInput(blob)
            with torch.no_grad():
                logits = model(torch.from_numpy(blob)).numpy()
            np.testing.assert_allclose(net.forward(), logits, atol=2e-4, rtol=2e-4)
        metadata = dict(state["config"], epoch=state["validation"]["epoch"],
                        model=path.stem, synthetic_only=True, shape=list(sample.shape),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (root / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for artifact in root.iterdir():
            artifact.replace(output / artifact.name)
    print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", nargs=2, action="append", metavar=("SHARD", "INDEX"),
                        required=True)
    args = parser.parse_args()
    if len(args.sample) != 3:
        parser.error("Pass --sample SHARD INDEX exactly three times")
    export(args.checkpoint, args.output, args.sample)
