"""Physics, clearance and isolation checks for the optional recovery starts."""
import math
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_contact import CONTACT_SCENARIOS, CONTACT_START, apply_contact_layouts
from mj_gpu import Navigation, SCENARIOS, SIZES, layouts
from mj_gpu_lidar import contacts, scan
from mj_gpu_physics import Physics, model


def samples(count=256):
    return torch.rand(count, 23, generator=torch.Generator().manual_seed(751))


def test_contact_mixture_keeps_other_layouts_and_rng_intact():
    assert CONTACT_START == len(SCENARIOS)
    u = samples()
    initial = layouts(u)
    modified = layouts(u)
    mask = torch.arange(len(u)) % 2 == 0
    before = torch.get_rng_state()
    apply_contact_layouts(u, *modified, mask)
    assert torch.equal(torch.get_rng_state(), before)
    for old, new in zip(initial, modified):
        assert torch.equal(new[~mask], old[~mask])
    assert set(modified[-1][mask].tolist()) == {10, 11, 12}


def test_navigation_mixes_only_requested_starts_and_preserves_input_size():
    env = Navigation(64, "cpu", 1701, evidence=True, contact_fraction=.4)
    obs = env.reset()
    assert obs.shape == (64, 113)
    assert env.scenario_names == SCENARIOS + CONTACT_SCENARIOS
    expected = env.task >= CONTACT_START
    assert expected.any() and not expected.all()
    assert torch.equal(contacts(env.physics.pose, env.boxes).any(1), expected)
    assert torch.equal(obs, env.reset())
    env.scenario = "contact_left"
    env.reset()
    assert (env.task == CONTACT_START).all()
    env.scenario = "open"
    env.reset()
    assert (env.task == 0).all()


@pytest.mark.parametrize("name", CONTACT_SCENARIOS)
def test_invisible_bar_and_free_detour(name):
    u = samples()
    start, goal, boxes, drive, task = layouts(u)
    apply_contact_layouts(u, start, goal, boxes, drive, task, task >= 0, name)
    assert (task == CONTACT_START + CONTACT_SCENARIOS.index(name)).all()
    hit = contacts(start, boxes)
    assert hit[:, 8].all() and (hit.sum(1) == 1).all()
    without_bar = boxes.clone()
    without_bar[:, 8, 4] = 0
    assert torch.equal(scan(start, boxes), scan(start, without_bar))
    # Reverse on the current heading. Then a circle enclosing every yaw of
    # the chassis (radius < 25 cm about the axle) can traverse three straight
    # segments around the foot, including the turns at both ends.
    back = -.30 * torch.stack((start[:, 2].cos(), start[:, 2].sin()), 1)
    side = .60 if name == "contact_right" else -.60
    turn = back.clone()
    turn[:, 1] = side
    past = goal.clone()
    past[:, 1] = side
    for a, b in ((back, turn), (turn, past), (past, goal)):
        gap = torch.maximum(torch.minimum(a, b)[:, None] - boxes[..., :2],
                            boxes[..., :2] - torch.maximum(a, b)[:, None])
        clearance = (gap - boxes[..., 2:4]).clamp_min(0).norm(dim=2)
        assert (clearance[boxes[..., 4] != 0] > .25).all()


@pytest.mark.parametrize("name,sign", list(zip(CONTACT_SCENARIOS, (1, -1, 0))))
def test_actual_mujoco_front_contacts(name, sign):
    u = samples(12)
    start, goal, boxes, drive, task = layouts(u)
    apply_contact_layouts(u, start, goal, boxes, drive, task, task >= 0, name)
    m = model(SIZES)
    d = mj.MjData(m)
    for pose, world in zip(start, boxes):
        mj.mj_resetData(m, d)
        yaw = float(pose[2])
        d.qpos[3], d.qpos[6] = math.cos(yaw/2), math.sin(yaw/2)
        enabled = (world[:, 4] != 0).numpy()
        d.mocap_pos[enabled, :2] = world[enabled, :2].numpy()
        mj.mj_forward(m, d)
        strikes = [c for c in d.contact if 0 not in c.geom]
        assert strikes
        assert all(set(c.geom) == {9, m.geom("chassis").id} for c in strikes)
        assert all(-.00031 < c.dist < -.00009 for c in strikes)
        if sign:
            assert all(sign * c.pos[1] > .10 for c in strikes)
        else:
            assert min(c.pos[1] for c in strikes) < -.10
            assert max(c.pos[1] for c in strikes) > .10


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_warp_initial_hit_and_release(device):
    u = samples(64).to(device)
    start, goal, boxes, drive, task = layouts(u)
    mask = task >= 0
    apply_contact_layouts(u, start, goal, boxes, drive, task, mask)
    plant = Physics(len(u), SIZES, device=device, dt=.1)
    plant.reset(mask, start, boxes, drive[:, 0])
    reverse = torch.zeros_like(goal)
    reverse[:, 0] = -.10
    for i in range(10):
        pose, _ = plant.step(reverse)
        assert not plant.fallen.any()
        if i == 0:
            assert plant.contacts.all()
    assert not plant.contacts.any()
    assert (pose[:, 0] < -.06).all()
