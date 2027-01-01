"""Small CPU checks for training labels, geometry and blind spots."""
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
import vision_train as train


def test_sensor_contract_preprocessing_and_output_shape(tmp_path):
    a = np.zeros((2, 240, 320, 3), np.uint8)
    a[0, :, :, 0] = 255
    labels = np.zeros(a.shape[:3], np.uint8)
    np.savez(tmp_path / "frame.npz", rgb=a, mask=labels)
    rgb, target = train.load_split(tmp_path, "cpu")
    image, _ = train.batch(rgb, target, torch.arange(2), False)
    assert image[0, :, 100, 100].tolist() == [1, 0, 0]
    with torch.inference_mode():
        scores = train.FloorNet().eval()(image)
    assert scores.shape == (2, 4, 60, 80)
    assert torch.isfinite(scores).all()


def test_labels_reserved_for_benchmark_cannot_leak_into_training(tmp_path):
    rgb = np.zeros((1, 240, 320, 3), np.uint8)
    mask = np.full(rgb.shape[:3], 4, np.uint8)
    np.savez(tmp_path / "invalid.npz", rgb=rgb, mask=mask)
    with pytest.raises(ValueError, match="Bad camera shard"):
        train.load_split(tmp_path, "cpu")


def test_low_confidence_is_scored_as_unknown_even_when_argmax_matches():
    class Ambiguous(torch.nn.Module):
        def forward(self, image):
            scores = image.new_zeros(len(image), 4, 60, 80)
            scores[:, 1] = .5
            scores[:, 1, :25] = 10
            return scores
    rgb = torch.zeros((1, 240, 320, 3), dtype=torch.uint8)
    result = train.evaluate(Ambiguous(), (rgb, torch.ones_like(rgb[..., 0])))
    assert result["full"]["recall"]["obstacle"] > .35
    assert result["lower"]["recall"]["obstacle"] == 0
    assert result["lower"]["confusion"][1][3] == 120 * 320
