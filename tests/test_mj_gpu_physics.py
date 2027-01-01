"""Small real MJWarp worlds. CPU works locally, CUDA additionally tests replay."""
import math
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

from mj_gpu_physics import Physics, RADIUS, TRACK, model


def test_model_keeps_cpu_mass_geometry_and_control_axes():
    m = model([(.02, .25, .02), (.25, .25, .005)])
    assert (m.nq, m.nv, m.nu, m.nmocap) == (9, 8, 2, 2)
    assert m.geom("chassis").id == 3
    assert m.geom("chassis").size == pytest.approx((.125, .125, .0355))
    assert m.geom("left").size[0] == pytest.approx(RADIUS)
    assert m.body("left").pos[1] - m.body("right").pos[1] == pytest.approx(TRACK)
    assert m.geom_size[1] == pytest.approx((.02, .25, .02))
    assert m.geom_size[2] == pytest.approx((.25, .25, .005))
    with pytest.raises(ValueError):
        model([(.1, .2, 0.)])
    with pytest.raises(ValueError):
        Physics(2, [(.1, .2, .3)], dt=.002)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="No CUDA device"))])
def test_cross_world_isolation_contacts_encoder_slip_and_masked_reset(device):
    p = Physics(5, [(.02, .2, .0175)], dt=.1, device=device)
    poses = torch.zeros(5, 3, device=device)
    poses[3, 2] = math.pi / 2
    # Identical geometry in worlds 0..2. The bar only exists in world 0.
    boxes = torch.tensor([[[.17, 0., .02, .2, kind]] for kind in (2, 0, 0, 0, 0)], device=device)
    grip = torch.tensor([.8, .8, .8, .8, .005], device=device)
    mask = torch.ones(5, dtype=torch.bool, device=device)
    p.reset(mask, poses, boxes, grip)
    cmd = torch.tensor([[.18, 0.], [.18, 0.], [0., 1.3], [.18, 0.], [.18, 0.]], device=device)
    for _ in range(10):
        pose, speed = p.step(cmd)
    assert not p.fallen.any()
    assert p.contacts.tolist() == [True, False, False, False, False]
    assert pose[0, 0].item() == pytest.approx(.17 - .02 - .039, abs=.005)
    assert pose[1, 0].item() == pytest.approx(.175, abs=.018)
    assert speed[1, 0].item() == pytest.approx(.18, abs=.02)
    assert 1.0 < pose[2, 2].item() < 1.38
    assert speed[2, 1].item() > 1.
    assert pose[3, 1].item() == pytest.approx(.175, abs=.018)
    assert pose[4, 0].item() < .08 and speed[4, 0].item() > .15

    # Reset just the stalled world, check that its neighbour keeps rolling.
    original = pose.clone()
    mask[1:] = False
    boxes[:, :, 4] = 0.
    poses[:, 0] = -.5
    p.reset(mask, poses, boxes)
    assert not p.contacts.any()
    assert torch.equal(p.pose[1:], original[1:])
    assert p.pose[0, 0] == -.5
    assert p.speed[0].abs().sum() == 0.
    after, _ = p.step(cmd)
    assert -.5 < after[0, 0].item() < -.48
    assert after[1, 0].item() > original[1, 0].item() + .014
