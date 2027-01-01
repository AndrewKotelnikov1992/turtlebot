"""Replay labelled MuJoCo scenes through the shipped JPEG/ONNX preview.

Scores low objects separately, with neither walls nor the vertical leg
credited for finding the horizontal support. No network or robot access.
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from mj_camera import Studio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/ecu" if (ROOT / "src/ecu").exists() else ROOT))
import vision


def evaluate(preview, count, seed, lighting):
    objects = {"bar": (4, 1), "cable": (5, 1), "carpet": (2, 2)}
    stats = {name: dict(visible=0, found=0, pixels=0, correct=0) for name in objects}
    dark = 0
    with Studio(seed, lighting=lighting) as studio:
        studio.mark_low_objects()
        for _ in range(count):
            image, truth = studio.capture()
            jpeg = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            result = preview.analyze(jpeg.tobytes(), "camera")
            prediction = np.full(truth.shape, 3, np.uint8)
            if result.get("dark"):
                dark += 1
            else:
                data = base64.b64decode(result["mask"].split(",")[1])
                pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
                for code, color in enumerate(vision.COLORS):
                    prediction[(pixels == color).all(axis=2)] = code
            for name, (label, expected) in objects.items():
                visible = truth == label
                area = int(visible.sum())
                if area < 100:
                    continue
                correct = int((prediction[visible] == expected).sum())
                item = stats[name]
                item["pixels"] += area
                item["correct"] += correct
                item["visible"] += 1
                item["found"] += int(correct * 2 >= area)
    return dict(frames=count, dark=dark, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=954683)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Provide a positive number of scenes")
    preview = vision.VisionPreview(Path(vision.__file__).with_name("vision_assets"))
    print(json.dumps({mode: evaluate(preview, args.count, args.seed, mode)
                      for mode in ("standard", "front", "dark")}, indent=2))
