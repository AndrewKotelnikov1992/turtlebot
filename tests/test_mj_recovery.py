"""Reward shaping uses simulator truth for scoring only."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_recovery import Recovery


def step(r, x, previous, count=0, hit=False, timeout=False):
    p = lambda v: torch.tensor([[v, 0., 0.]])
    d = lambda v: torch.tensor([v])
    off = d(False)
    r.contact_limit(d(hit), d(count), d(.1), d(.1))
    return r.reward(p(previous), p(x), d(1.-x), d(x-previous), d(0.), d(hit),
                    d(count), off, off, off, d(timeout), off).item()


def test_contact_credit_limited_to_first_release_and_new_progress():
    r = Recovery(torch.ones(1))
    first = step(r, 0., 0., 1, True)
    assert first < -2.4
    assert step(r, 0., 0., 1) < 0  # commands alone do not release the body
    assert step(r, -.08, 0., 1) > 0
    assert step(r, -.09, -.08, 1) < 0  # no unbounded reverse bonus
    assert step(r, 0., -.09, 2, True) + step(r, -.08, 0., 2) < 0
    passed = step(r, .11, -.08, 2)
    assert r.passed.item()
    step(r, -.08, .11, 2)
    assert step(r, .11, -.08, 2) < passed - .7
    # Even the ideal retreat and subsequent bypass cost more than clean travel.
    assert first + 14.*.08 + .75 < 0


def test_no_progress_penalty_tolerates_turns_but_not_oscillation():
    r = Recovery(torch.ones(1))
    cost = step(r, 0., 0.)
    for _ in range(10):
        assert step(r, 0., 0.) == pytest.approx(cost)
    for _ in range(24):
        step(r, .005, 0.)
        step(r, 0., .005)
    assert step(r, 0., 0.) < cost - .05
    assert step(r, 0., 0., timeout=True) < -3.
    step(r, .03, 0.)
    assert step(r, .03, .03) == pytest.approx(cost)


def test_braking_allowance_is_bounded_and_resets_per_world():
    r = Recovery(torch.ones(2))
    for t in range(1, 13):
        old = torch.tensor([.18, max(-.10, .18 - .035*(t-1))])
        cmd = torch.tensor([.18, max(-.10, .18 - .035*t)])
        limit = r.contact_limit(torch.ones(2, dtype=torch.bool), torch.full((2,), t), old, cmd)
        assert limit.tolist() == [t >= 8, t >= 12]
    r.impact.fill_(.1)
    r.retreat.fill_(.08)
    r.passed.fill_(True)
    r.reset(torch.tensor([False, True]), torch.tensor([3., 2.]))
    assert r.best.tolist() == r.mark.tolist() == [1., 2.]
    assert r.grace.tolist() == [0., 0.]
    assert r.impact[0].min() > .09 and r.impact[1].count_nonzero() == 0
    assert r.retreat[0] > .07 and r.retreat[1] == 0
    assert r.passed.tolist() == [True, False]
