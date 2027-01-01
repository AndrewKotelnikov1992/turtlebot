"""The identical Warp kernels must also run on hosts without CUDA."""
import math
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("warp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_gpu_lidar import BAR, CARPET, DISABLED, MIRROR, WALL, contacts, scan


@pytest.fixture(params=["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def device(request):
    return request.param


def test_axle_offset_angular_order_batch_and_parallel_rays(device):
    poses = torch.tensor([[0., 0., 0.], [1., 0., math.pi / 2]], device=device)
    # Expanded views check strides and ensure there is no cross-world leakage.
    boxes = torch.tensor([[[2., 0., .1, .2, WALL], [1., 2., .1, .1, WALL],
                           [-.4, 0., .01, .1, WALL], [0., -.4, .1, .01, DISABLED]]],
                         device=device).expand(2, -1, -1)
    result = scan(poses, boxes, beams=4)
    assert result.device == poses.device
    assert result[0].tolist() == pytest.approx([.3569, 6., 1.9331, 6.], abs=1e-5)
    assert result[1].tolist() == pytest.approx([6., .90, 1.9331, 1.39], abs=1e-5)
    assert (scan(poses, boxes, beams=4, max_range=.35) == .35).all()


def test_low_obstacles_below_lidar_plane_and_asymmetric_chassis(device):
    pose = torch.zeros((1, 3), device=device)
    boxes = torch.tensor([[[.06, 0., .01, .1, BAR], [-.19, 0., .01, .1, CARPET],
                           [.03, 0., .01, .1, BAR], [0., 0., 1., 1., DISABLED],
                           [-.22, 0., .005, .1, MIRROR]]], device=device)
    assert scan(pose, boxes, mirror_dropout=1., mirror_reflect=0.).min() == 6.
    assert contacts(pose, boxes).tolist() == [[False, True, True, False, False]]
    assert contacts(pose, boxes, margin=.02).tolist() == [[True, True, True, False, True]]


def test_rotated_corner_is_not_a_bounding_box(device):
    pose = torch.tensor([[0., 0., math.pi / 4]], device=device)
    c = -.086 * math.sqrt(.5)
    boxes = torch.tensor([[[c + .15, c + .15, .005, .005, WALL],
                           [c + .15, c, .005, .005, WALL]]], device=device)
    assert contacts(pose, boxes).tolist() == [[False, True]]


def test_solid_mirror_one_bounce_and_seeded_noise(device):
    pose = torch.zeros((64, 3), device=device)
    boxes = torch.tensor([[[.5, 0., .02, 2., MIRROR], [-1., 0., .02, 2., WALL]]],
                         device=device).repeat(len(pose), 1, 1)
    direct = scan(pose, boxes, beams=4, mirror_dropout=0., mirror_reflect=0.)
    assert direct[0, 2].item() == pytest.approx(.5131, abs=1e-5)
    bounce = dict(beams=4, mirror_dropout=0., mirror_reflect=1.)
    assert scan(pose, boxes, **bounce)[0, 2].item() == pytest.approx(1.9731, abs=1e-5)
    assert scan(pose, boxes, max_range=1.8, **bounce)[0, 2] == 1.8
    first = scan(pose, boxes, seed=103, step=42)
    assert torch.equal(scan(pose, boxes, seed=103, step=42), first)
    assert not torch.equal(scan(pose, boxes, seed=103, step=43), first)
    assert (scan(pose, boxes, dropout=1.) == 6.).all()
    boxes[:, 1, 4] = MIRROR
    assert (scan(pose, boxes, **bounce) == 6.).all()
    pose[:, 0] = .45
    assert contacts(pose, boxes)[:, 0].all()


def test_subrays_catch_thin_legs_between_beams(device):
    pose = torch.zeros((1, 3), device=device)
    boxes = torch.tensor([[[1., .022, .005, .004, WALL]]], device=device)
    assert scan(pose, boxes).min() == 6.
    assert 1.02 < scan(pose, boxes, subrays=3).min() < 1.04


def test_contract_and_empty_room():
    pose = torch.zeros((1, 3))
    empty = torch.empty((1, 0, 5))
    assert scan(pose, empty).min() == 6.
    assert contacts(pose, empty).shape == (1, 0)
    with pytest.raises(ValueError):
        scan(pose.double(), empty)
    with pytest.raises(ValueError):
        contacts(pose, empty[:, :, :4])
    with pytest.raises(ValueError):
        scan(pose, empty, mirror_reflect=.6, mirror_dropout=.5)
    with pytest.raises(ValueError):
        scan(pose, empty, subrays=0)


def test_native_mujoco_agrees_on_static_scene(device):
    pytest.importorskip("mujoco")
    import numpy as np
    from mj_scene import Physics, _walls
    from robot_bringup.floor import Floor

    cells = np.zeros((100, 100), np.int8)
    cells[49:64, 70:75] = 100
    floor = Floor(cells, .04, [-2., -2.], [])
    world = Physics(floor)
    start = (.25, -.3, .7)
    world.reset(start)
    pose = torch.tensor([start], device=device)
    boxes = torch.tensor([[(*box, WALL) for box in _walls(floor)]], dtype=torch.float32, device=device)
    # Native MuJoCo repeats the rear-facing ray at the end of each scan.
    result = scan(pose, boxes, beams=454)[0].cpu().numpy()
    np.testing.assert_allclose(result, world.scan()[:-1], atol=.002)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_current_torch_stream_is_respected():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        pose = torch.zeros((128, 3), device="cuda")
        boxes = torch.zeros((128, 16, 5), device="cuda")
        boxes[:, :, 0] = 1.
        boxes[:, :, 2:4] = .1
        boxes[:, :, 4] = WALL
        ranges = scan(pose, boxes)
        hit = contacts(pose, boxes)
        ok = torch.all((ranges[:, 48] - .9331).abs() < 1e-5) & ~hit.any()
    stream.synchronize()
    assert ok
