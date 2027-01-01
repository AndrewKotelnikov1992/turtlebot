import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_evidence import Evidence, DIM


def frame(command=.15, wheel=.15, body=.15, turn=0., yaw=0., actual=0.):
    obs = torch.zeros(1, 105)
    obs[0, 99:] = torch.tensor([command*5, turn*.7, wheel*5, yaw*.7, body*5, actual*.7])
    return obs


def test_blocked_approach_is_symmetric_and_clears_per_world():
    e = Evidence(3, "cpu")
    reset = torch.ones(3, dtype=torch.bool)
    moving = frame().repeat(3, 1)
    first = e.augment(moving, reset)
    assert first.shape == (3, 105+DIM)
    assert first[:, 105:].count_nonzero() == 0
    blocked = torch.cat([frame(wheel=.04, body=.01, yaw=w, actual=w) for w in (.15, -.15, 0)])
    out = e.augment(blocked, ~reset)
    assert torch.equal(out[:, :105], blocked)
    assert out[:, -2:].tolist() == [[1., 1.], [1., -1.], [1., 0.]]
    out = e.augment(moving, torch.tensor([True, False, False]))
    assert out[0, 105:].count_nonzero() == 0
    assert out[1, -1] < -.9
    for _ in range(20):
        out = e.augment(moving, ~reset)
    assert not out[:, -2:].any()


def test_no_side_from_planned_turn_or_uncorroborated_slip():
    e = Evidence(1, "cpu")
    keep = torch.tensor([False])
    e.augment(frame(), ~keep)
    assert e.augment(frame(turn=.4, yaw=.45, actual=.45), keep)[0, -2] == 0
    assert e.augment(frame(body=0., wheel=.15), keep)[0, -1] == 0
    assert e.memory.item() == 1.
    e.augment(frame(), ~keep)
    assert e.augment(frame(body=0., wheel=.04, yaw=.3, actual=-.3), keep)[0, -1] == 0


def test_braking_and_one_delayed_packet_do_not_latch():
    e = Evidence(1, "cpu")
    keep = torch.tensor([False])
    e.augment(frame(), ~keep)
    assert e.augment(frame(command=0., wheel=0., body=0.), keep)[0, -2] == 0
    assert e.augment(frame(command=.12, wheel=0., body=0.), keep)[0, -2] == 0
    assert e.augment(frame(), keep)[0, -2] == 0
