"""Automatic draft alignment must be stronger than a user-supplied hint."""

import numpy as np
import pytest

from robot_bringup.relocalize import DraftSearch, near
from test_relocalize import apartment, scan


POSE = (2.65, -0.78, 1.3)
ODOM = (-1.0, 0.5, 0.1)


@pytest.fixture
def search():
    worker = DraftSearch(apartment())
    try:
        yield worker
    finally:
        worker.worker.shutdown()


def test_three_stationary_observations_then_only_one_auto_reload(search):
    rng = np.random.default_rng(42)
    points = scan(POSE)

    def fresh():
        return points + rng.normal(0, 0.005, points.shape)

    assert search.candidate(0, 1, fresh(), ODOM) is None
    for i in range(3):
        assert search.candidate(i + 1, 2 * i + 2, fresh(), ODOM) is None
        assert search.job.result(timeout=5) is not None
        # A duplicate or out-of-order LaserScan must never produce a vote.
        assert search.candidate(i + 1.05, 2 * i + 2, points, ODOM) is None
        assert search.candidate(i + 1.08, 2 * i + 1, points, ODOM) is None
        assert len(search.votes) == i
        result = search.candidate(i + 1.1, 2 * i + 3, fresh(), ODOM)
        if i < 2:
            assert result is None
    assert near(result, POSE, 0.07, 0.04)
    assert not search.enabled
    search.reset()
    assert search.candidate(8, 8, fresh(), ODOM) is None
    assert search.candidate(9, 9, fresh(), ODOM) is None and search.job is None


def test_stationary_window_and_manual_preemption(search):
    points = scan(POSE)
    assert search.candidate(0, 1, points, ODOM) is None
    assert search.candidate(1, 2, points, ODOM) is None
    assert search.job.result(timeout=5) is not None
    assert search.candidate(1.1, 3, points, ODOM) is None and search.votes
    moved = (-0.97, 0.5, 0.1)
    assert search.candidate(1.3, 4, points, moved) is None and not search.votes
    assert search.candidate(1.8, 5, points, moved) is None and search.job is None
    assert search.candidate(2, 6, points, moved) is None and search.job
    search.disable()
    assert search.candidate(3, 7, points, moved) is None
    assert not search.enabled and not search.votes
    hint = search.worker.submit(search.locator.search, points, list(POSE))
    assert near(hint.result(timeout=5), POSE, 0.05, 0.03)


def test_draft_rejects_repeated_rooms_and_limits_retries(search, monkeypatch):
    points = scan(POSE)
    twins = DraftSearch(apartment(twins=True))
    try:
        assert twins.match(points) is None
    finally:
        twins.worker.shutdown()

    # A marginal vote can be valid on a saved map but falls below the
    # stricter threshold for reloading a draft.
    monkeypatch.setattr(search.locator, "search", lambda *a, **kw: POSE)
    monkeypatch.setattr(
        search.locator, "agreement", lambda *a, **kw: 0.77,
    )
    assert search.candidate(0, 1, points, ODOM) is None
    for i in range(9):
        t = 4 * i + 1
        assert search.candidate(t, 2 * i + 2, points, ODOM) is None
        assert search.job.result(timeout=5) is None
        assert search.candidate(t + 0.1, 2 * i + 3, points, ODOM) is None
        assert not search.votes
    assert not search.enabled
    assert search.candidate(80, 90, points, ODOM) is None and search.job is None


def test_cropped_edges_cannot_supply_a_majority_of_evidence():
    pose = (0, 0, 0.068)
    points = scan(pose)
    floor = apartment()
    # SLAM Toolbox sometimes clips the furthest x/y wall cells.
    floor.raw[-1, :] = floor.raw[:, -1] = 0
    partial = DraftSearch(floor)
    try:
        assert near(partial.match(points), pose, 0.07, 0.04)
    finally:
        partial.worker.shutdown()
    # With a third edge missing the cropped support outweighs the real hits.
    floor.raw[:, 0] = 0
    cropped = DraftSearch(floor)
    try:
        assert cropped.locator.agreement(pose, points) >= 0.8
        assert not cropped.agrees(pose, points)
    finally:
        cropped.worker.shutdown()
