"""Replay controller observations without access to simulator contact flags."""
import math
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_detour import (ACROSS, BACK, EVIDENCE, FRAME, FREE, IN, MEMORY, OUT,
                       PASS, STOP, Detour)


def frame(v=0., w=0., wheel=None, motion=None, rotation=None, latch=0., side=0.):
    """Same scaling as the 10 Hz lidar, wheel and estimated motion packet."""
    data = torch.zeros(1, EVIDENCE)
    data[0, 99:105] = torch.tensor([5*v, .7*w, 5*(v if wheel is None else wheel),
                                    .7*w, 5*(v if motion is None else motion),
                                    .7*(w if rotation is None else rotation)])
    data[0, 111:113] = torch.tensor([latch, side])
    return data


def tick(controller, **kwargs):
    return controller.update(frame(**kwargs), torch.tensor([False]))


def request(controller):
    # Even a policy demanding forward motion must respect a release or stop.
    return controller.action(torch.tensor([[1., 0.]])).squeeze(0).tolist()


def finish_phase(controller, phase, expected):
    """Ideal sensor replay. Follow requests until the controller changes phase."""
    assert controller.phase.item() == phase
    for _ in range(100):
        throttle, steer = request(controller)
        if phase in (OUT, IN):
            tick(controller, w=1.35*steer)
        else:
            tick(controller, v=.04+.14*throttle)
        if controller.phase.item() != phase:
            break
    assert controller.phase.item() == expected


def test_reset_is_per_world_and_replaying_uses_only_new_observations():
    d = Detour(2, "cpu")
    impact = frame(latch=1., side=1.).repeat(2, 1)
    d.update(impact, torch.tensor([False, False]))
    packet = frame(v=-.09).repeat(2, 1)
    d.update(packet, torch.tensor([False, False]))
    out = d.update(impact, torch.tensor([True, False]))
    assert out.shape == (2, FRAME)
    assert torch.equal(out[:, :EVIDENCE], impact)
    assert out[0, EVIDENCE:].count_nonzero() == 0
    assert d.phase.tolist() == [FREE, BACK]
    assert d.attempt.tolist() == [0, 1]
    assert d.x[0] == 0 and d.x[1] < 0
    fresh = Detour(1, "cpu")
    for obs in (frame(), frame(v=.12), frame(latch=1., side=-1.), frame(v=-.08)):
        replay = d.update(obs.repeat(2, 1), torch.tensor([False, False]))
        torch.testing.assert_close(replay[:1], fresh.update(obs, torch.tensor([False])))


def test_no_false_release_on_idle_stale_evidence_or_first_delayed_packet():
    d = Detour(1, "cpu")
    for obs in (frame(), frame(latch=.90, side=1.), frame(v=.1, wheel=0., motion=0.),
                frame(v=.1), frame(w=.8), frame()):
        features = d.update(obs, torch.tensor([False]))
        assert d.phase.item() == FREE
        assert features[:, EVIDENCE:EVIDENCE+MEMORY].count_nonzero() == 0
        assert request(d) == [1., 0.]
    tick(d, latch=1., side=-1.)
    assert d.phase.item() == BACK
    throttle, steer = request(d)
    assert .04+.14*throttle < 0 and steer == 0


def test_integrates_measured_body_translation_and_yaw_in_first_stall_frame():
    d = Detour(1, "cpu")
    tick(d, v=.16, w=.4)
    tick(d, latch=1.)
    assert d.x.item() == d.y.item() == d.yaw.item() == 0
    tick(d, v=-.1, wheel=-.1, motion=-.06, rotation=.8)
    assert d.yaw.item() == pytest.approx(.08)
    assert d.x.item() == pytest.approx(-.006*math.cos(.04))
    assert d.y.item() == pytest.approx(-.006*math.sin(.04))
    tick(d, v=-.1, wheel=-.1, motion=0.)
    assert d.retreat.item() == pytest.approx(.006)


@pytest.mark.parametrize("side", [-1., 1.])
def test_each_side_gets_a_wider_pass_before_bounded_stop(side):
    d = Detour(1, "cpu")
    headings = []
    for attempt in range(1, 5):
        tick(d, latch=1., side=side)
        assert d.attempt.item() == attempt
        finish_phase(d, BACK, OUT)
        finish_phase(d, OUT, ACROSS)
        headings.append(d.yaw.item())
    assert all(angle*side < 0 for angle in headings[:2])
    assert all(angle*side > 0 for angle in headings[2:])
    assert abs(headings[1]) > abs(headings[0])
    assert abs(headings[3]) > abs(headings[2])
    for _ in range(3):
        tick(d, latch=1., side=side)
        assert d.phase.item() == STOP
        throttle, steer = request(d)
        assert abs(.04+.14*throttle) < .01 and steer == 0


@pytest.mark.parametrize("blocked", [True, False], ids=["rear-veto", "spinning-wheels"])
def test_no_blind_turn_if_body_cannot_reverse(blocked):
    d = Detour(1, "cpu")
    tick(d, latch=1.)
    for _ in range(100):
        tick(d, v=0. if blocked else -.1, motion=0.)
        assert request(d)[1] == 0
        if d.phase.item() != BACK:
            break
    assert d.phase.item() == STOP
    assert d.attempt.item() == 1


@pytest.mark.parametrize("clear", [False, True])
def test_reentry_uses_next_attempt_until_clear_of_the_obstacle(clear):
    d = Detour(1, "cpu")
    tick(d, latch=1., side=-1.)
    for phase, nxt in ((BACK, OUT), (OUT, ACROSS), (ACROSS, IN), (IN, PASS), (PASS, FREE)):
        finish_phase(d, phase, nxt)
    assert d.attempt.item() == 1 and request(d) == [1., 0.]
    if clear:
        for _ in range(50):
            features = tick(d, v=.16)
        assert features[:, EVIDENCE:EVIDENCE+MEMORY].count_nonzero() == 0
        assert d.attempt.item() == 0
    tick(d, latch=1., side=1.)
    assert d.phase.item() == BACK
    assert d.attempt.item() == (1 if clear else 2)


def test_detour_request_passes_through_normal_slew_limit_and_rear_veto():
    pytest.importorskip("mujoco_warp")
    from mj_gpu import Navigation
    env = Navigation(2, "cpu", 31, evidence=True, detour=True)
    env.reset()
    env.detour.update(frame(latch=1.).repeat(2, 1), torch.tensor([False, False]))
    # A bare floor in world zero, an obstacle directly behind in world one.
    env.points = (torch.tensor([[-2.], [-.30]]), torch.zeros(2, 1))
    applied, veto = env.act(torch.ones(2, 2))
    assert veto.tolist() == [False, True]
    assert -.03501 < env.cmd[0, 0] < 0 and env.cmd[0, 1] == 0
    assert not env.cmd[1].any() and not applied[1].any()
