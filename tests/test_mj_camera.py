"""MuJoCo front optics, class identities and bounded offline shard generation.

Use MUJOCO_GL=egl (or osmesa) for the actual headless render checks.
"""

import math
import os
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
import mj_camera as camera
from mj_scene import Physics
from robot_bringup.floor import Floor


render = pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") not in {"egl", "osmesa"} and not os.environ.get("DISPLAY"),
    reason="choose an off-screen backend with MUJOCO_GL=egl or osmesa",
)


@pytest.fixture
def world():
    floor = Floor(np.zeros((100, 100), np.int8), .04, [-2., -2.], [])
    return Physics(floor, [
        dict(kind="bar", x=.3, y=0., height=.035, width=.04, depth=.4),
        dict(kind="carpet", x=.2, y=0., height=.01, width=.08, depth=.16),
    ])


def test_camera_centre_and_axes_follow_chassis(world):
    world.reset((.1, -.4, math.pi / 2))
    index = world.model.camera("front").id
    np.testing.assert_allclose(world.data.cam_xpos[index], [.1, -.361, .04363], atol=.0002)
    axes = world.data.cam_xmat[index].reshape(3, 3)
    np.testing.assert_allclose(-axes[:, 2], [0, 1, 0], atol=.001)
    np.testing.assert_allclose(axes[:, 0], [1, 0, 0], atol=.001)


@render
def test_camera_sees_low_floor_obstacles_and_has_no_effect_on_navigation(world):
    world.reset((0., 0., 0.))
    scan = world.scan()
    before = world.data.qpos.copy()
    assert scan[227] == pytest.approx(2.0331, abs=.0001)
    with camera.Camera(world) as view:
        frame, labels = view.capture()
        assert frame.shape == (240, 320, 3) and frame.dtype == np.uint8
        assert labels.shape == (240, 320) and labels.dtype == np.uint8
        assert labels[146, 160] == camera.OBSTACLE
        assert camera.CARPET in labels[:, 160]
        assert labels[-1, 160] == camera.FLOOR
        np.testing.assert_array_equal(world.data.qpos, before)
        np.testing.assert_allclose(world.scan(), scan)
        assert world.data.time == 0.
        world.reset((0., 0., math.pi / 2))
        _, turned = view.capture()
        assert turned[146, 160] == camera.FLOOR
        assert camera.CARPET not in turned


@render
def test_dataset_is_seeded_aligned_and_atomically_split(tmp_path, monkeypatch):
    monkeypatch.setattr(camera, "SHARD", 3)
    camera.generate(tmp_path, 4, 983)
    shards = sorted(tmp_path.glob("*.npz"))
    assert [f.name for f in shards] == ["000000.npz", "000001.npz"]
    assert not list(tmp_path.glob("*.tmp"))
    with np.load(shards[0]) as first, np.load(shards[1]) as last:
        assert first["rgb"].shape == (3, 240, 320, 3)
        assert last["mask"].shape == (1, 240, 320)
        assert first["mask"].min() == 0 and first["mask"].max() <= 3
        assert not np.array_equal(first["mask"][0], first["mask"][1])
        with camera.Studio(983) as other:
            rgb, mask = other.capture()
            np.testing.assert_array_equal(rgb, first["rgb"][0])
            np.testing.assert_array_equal(mask, first["mask"][0])
    with pytest.raises(FileExistsError):
        camera.generate(tmp_path, 4, 0)


def test_invalid_dataset_count_is_rejected_without_graphics(tmp_path):
    with pytest.raises(ValueError):
        camera.generate(tmp_path, 0, 983)


@render
def test_front_lights_change_rgb_only_and_preserve_floor_detail(tmp_path):
    result = {}
    for mode in camera.LIGHTING:
        camera.generate(tmp_path / mode, 5, 983, lighting=mode)
        with np.load(tmp_path / mode / "000000.npz") as shard:
            result[mode] = shard["rgb"], shard["mask"]
    standard, labels = result["standard"]
    front, front_labels = result["front"]
    dark, dark_labels = result["dark"]
    np.testing.assert_array_equal(labels, front_labels)
    np.testing.assert_array_equal(labels, dark_labels)
    floor = labels == camera.FLOOR
    assert dark[floor].mean() < 12.
    assert dark[floor].mean() + 15 < front[floor].mean() < standard[floor].mean()
    assert np.quantile(front[floor], .99) < 225
    assert np.std(front[floor]) > 12.
    with camera.Studio(983) as default:
        np.testing.assert_array_equal(standard[0], default.capture()[0])
