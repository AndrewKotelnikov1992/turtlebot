"""The simulated IMU observes only substep kinematics, including on CPU."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_virtual_imu import DIM, MIRROR, VirtualIMU


def test_native_oversampling_rotation_and_short_peak():
    sensor = VirtualIMU(1, "cpu", noisy=False)
    reset = torch.tensor([True])
    assert sensor.read(reset).count_nonzero() == 0
    c = math.sqrt(.5)
    d = SimpleNamespace(qpos=np.array([0., 0., 0., c, 0., 0., c]),
                        qvel=np.zeros(6), qacc=np.zeros(6))
    for i in range(40):
        # A startup transient, then 2.5 ms of braking on the +Y world axis.
        d.qacc[1] = 100. if i == 0 else (-16. if i == 16 else 0.)
        sensor.cpu_substep(d)
    output = sensor.read(~reset)
    expected = torch.tensor([[-8./20, 0., 0., 0., -.4/3, 0.]])
    torch.testing.assert_close(output, expected)
    with pytest.raises(ValueError, match="Incomplete"):
        sensor.read(~reset)


def test_seeded_noise_does_not_consume_policy_rng_or_cross_reset_lanes():
    sensor = VirtualIMU(2, "cpu")
    generator = torch.get_rng_state()
    both = torch.tensor([True, True])

    def replay(seed, partial):
        sensor.seed(seed)
        assert not sensor.read(both).any()
        first = sensor.read(~both)
        bias = sensor.bias.clone()
        next_frame = sensor.read(torch.tensor([partial, False]))
        if partial:
            assert not next_frame[0].any()
            assert not torch.equal(sensor.bias[0], bias[0])
        assert torch.equal(sensor.bias[1], bias[1])
        return torch.stack([first, next_frame, sensor.read(~both)])

    a = replay(781, True)
    assert a.shape == (3, 2, DIM)
    assert torch.equal(a, replay(781, True))
    assert torch.equal(a[:, 1], replay(781, False)[:, 1])
    assert not torch.equal(a, replay(902, True))
    assert torch.equal(generator, torch.get_rng_state())


def test_reset_drops_gyro_history_and_settling_without_hiding_next_frame():
    sensor = VirtualIMU(2, "cpu", noisy=False)
    both = torch.tensor([True, True])
    sensor.read(both)
    sensor.raw[:, :, 6] = .3
    sensor.read(torch.tensor([True, False]))
    sensor.raw.zero_()
    sensor.raw[:, 0, 7] = -80.
    output = sensor.read(~both)
    assert not output[0].any()
    assert output[1, 0] == -1.
    assert output[1, 3].item() == pytest.approx(-.75)
    sensor.raw[0, :, 7] = float("nan")
    sensor.raw[1, :, 6] = float("inf")
    assert torch.isfinite(sensor.read(~both)).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_warp_corner_strikes_have_opposite_yaw_and_no_straight_false_hit(device):
    pytest.importorskip("mujoco_warp")
    from mj_gpu_physics import Physics

    sensor = VirtualIMU(4, device, noisy=False)

    class Instrumented(Physics):
        def _substep(self):
            super()._substep()
            sensor.substep(self.d)

    plant = Instrumented(4, [(.025, .24, .0175)], dt=.1, device=device)
    mask = torch.ones(4, dtype=torch.bool, device=device)
    boxes = torch.tensor([[[.12, y, .025, .24, k]] for y, k in
                          ((0., 0), (.30, 2), (-.30, 2), (0., 2))], device=device)
    plant.reset(mask, torch.zeros((4, 3), device=device), boxes)
    sensor.read(mask)
    records = []
    for _ in range(4):
        plant.step(torch.tensor([[.18, 0.]]*4, device=device))
        records.append(sensor.read(~mask))
    result = records[-1].cpu()
    assert result.abs().max() <= 1.
    assert result[0, 0] > -.35 and result[1:, 0].max() < -.5
    assert result[1, 3] > .2 and result[2, 3] < -.2
    assert result[[0, 3], 3].abs().max() < .08
    torch.testing.assert_close(result[1], result[2]*torch.tensor(MIRROR), atol=.05, rtol=.05)
