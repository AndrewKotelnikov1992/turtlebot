"""Contract checks for the optional, fully offline batched navigation task."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_gpu import BEAMS, MAX_STEPS, Navigation, SCENARIOS, layouts, shield
from mj_gpu_lidar import contacts


@pytest.mark.parametrize("name", SCENARIOS)
def test_start_and_goal_have_clearance(name):
    u = torch.rand(256, 23, generator=torch.Generator().manual_seed(751))
    start, goal, boxes, drive, task = layouts(u, name)
    assert (task == SCENARIOS.index(name)).all()
    assert not contacts(start, boxes).any()
    assert not contacts(torch.cat([goal, torch.zeros(256, 1)], 1), boxes).any()
    assert (drive[:, 0] > 0).all()


def test_veto_allows_backing_out():
    xy = (torch.full((3, 5), .12), torch.zeros(3, 5))
    commands = torch.tensor([[.14, 0.], [-.08, 0.], [0., 0.]])
    assert shield(xy, commands).tolist() == [True, False, False]


def test_detour_mixed_training_timeout_and_sensor_reset():
    env = Navigation(4, "cpu", seed=712, evidence=True, detour=True, mirror=True,
                     recovery=True, retry_mix=True, imu=True)
    assert env.reset().shape == (4, 129)
    env.age.fill_(MAX_STEPS - 1)
    obs, _, done, info = env.step(torch.zeros(4, 2))
    assert done.tolist() == info["timeout"].tolist() == [False, True, True, True]
    assert env.age.tolist() == [MAX_STEPS, 0, 0, 0]
    assert not obs[1:, 113:].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_integration_masked_reset_and_repeatable_evaluation():
    env = Navigation(64, "cuda:0", 22)
    obs = env.reset()
    assert obs.shape == (64, BEAMS+9)
    assert torch.isfinite(obs).all()
    env.age[0] = MAX_STEPS-1
    actions = torch.zeros(64, 2, device=obs.device)
    actions[:, 0] = .8
    for i in range(6):
        new, reward, done, info = env.step(actions)
        assert torch.isfinite(new).all() and torch.isfinite(reward).all()
        assert not info["invalid"].any()
        if i == 0:
            assert done.sum() == 1 and done[0] and info["timeout"][0]
            assert env.cmd[0].abs().sum() == 0 and env.age[0] == 0
            assert env.age[1] == 1 and env.cmd[1, 0] > 0
    torch.testing.assert_close(env.reset(seed=22), obs)
