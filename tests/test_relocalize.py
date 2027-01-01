import math

import numpy as np
from robot_bringup.floor import Floor
from robot_bringup.relocalize import Locator, Search, near


def apartment(twins=False):
    data = np.zeros((101, 151), dtype=np.int8)
    data[:, 0] = data[:, -1] = data[0, :] = data[-1, :] = 100
    data[:36, 87] = data[64:, 87] = 100
    if twins:
        data = np.tile(data, (1, 2))
    return Floor(data, 0.04, [-2.02, -2.02], [])


def scan(pose):
    x, y, a = pose
    theta = np.linspace(-math.pi, math.pi, 454, endpoint=False) + math.pi / 454
    dx, dy = np.cos(a + theta), np.sin(a + theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = np.minimum(
            np.where(dx > 0, (4 - x) / dx, (-2 - x) / dx),
            np.where(dy > 0, (2 - y) / dy, (-2 - y) / dy),
        )
        wall = (1.5 - x) / dx
        distance = np.where(
            (wall > 0) & (np.abs(y + wall * dy) > 0.55),
            np.minimum(wall, distance),
            distance,
        )
    return np.column_stack([distance * np.cos(theta), distance * np.sin(theta)])


def test_translation_and_rotation():
    locator = Locator(apartment())
    for pose in [(0, 0, 0), (2.65, -0.78, 1.30), (-1.2, 0.3, -1.7)]:
        points = scan(pose)
        points[:30] *= 0.6
        points += np.random.default_rng(42).normal(0, 0.008, points.shape)
        found = locator.search(points)
        assert found and near(found, pose, 0.07, 0.04)


def test_ambiguous_and_incomplete():
    p = scan((2.65, -0.78, 1.3))
    assert Locator(apartment(twins=True)).search(p) is None
    assert Locator(apartment()).search(p[:30]) is None
    assert Locator(apartment()).search(p * 0.32) is None
    empty = apartment()
    empty.raw[:] = 0
    assert Locator(empty).search(p) is None


def test_search_drops_stale_result():
    search = Search(apartment())
    try:
        p = scan((0, 0, 0))
        assert search.update(0, p) is None
        assert search.update(0.25, p) is None and search.job is None
        assert search.update(1, p) is None and search.job is not None
        assert search.job.result(timeout=5)
        q = scan((2.65, -0.78, 1.3))
        assert search.update(2, q) is None and search.job is None
        assert search.update(3, q) is None
        search.job.result(timeout=5)
        assert search.update(4, q) is None and len(search.votes) == 1
        for t in (5, 7):
            assert search.update(t, q) is None
            search.job.result(timeout=5)
            result = search.update(t + 1, q)
            if t == 5:
                assert result is None and len(search.votes) == 2
        assert near(result, [2.65, -0.78, 1.3], 0.07, 0.04)
        assert not search.votes
    finally:
        search.worker.shutdown()


def test_hint_selects_one_of_two_identical_rooms():
    locator = Locator(apartment(twins=True))
    for pose in [(2.65, -0.78, 1.3), (2.65, -0.78, -3.1)]:
        points = scan(pose)
        points[:30] *= 0.6
        points += np.random.default_rng(42).normal(0, 0.008, points.shape)
        for angle in [None, math.remainder(pose[2] - 0.52, math.tau)]:
            found = locator.search(points, hint=[2.22, -0.47, angle])
            assert found and near(found, pose, 0.04, 0.025)
    assert locator.search(points, hint=[-1.6, 1.5, None]) is None
    assert locator.search(points, hint=[2.65, -0.78, -1.6]) is None
    assert locator.search(points[:30], hint=[2.65, -0.78, None]) is None


def test_symmetric_room_needs_direction():
    data = np.zeros((101, 101), dtype=np.int8)
    data[:, 0] = data[:, -1] = data[0, :] = data[-1, :] = 100
    locator = Locator(Floor(data, 0.04, [-2.02, -2.02], []))
    angles = np.linspace(-math.pi, math.pi, 460, endpoint=False)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    points = 2 * rays / np.max(np.abs(rays), axis=1, keepdims=True)
    assert locator.search(points, hint=[0.25, 0.2, None]) is None
    found = locator.search(points, hint=[0.25, 0.2, 0.3])
    assert found and near(found, [0, 0, 0], 0.03, 0.02)


def test_consensus_rejects_occlusion_and_identical_rooms():
    points = scan((2.65, -0.78, 1.3))
    assert Locator(apartment(twins=True)).search(points, for_consensus=True) is None
    blocked = points.copy()
    blocked[:365] *= 0.18 / np.linalg.norm(blocked[:365], axis=1)[:, None]
    assert Locator(apartment()).search(blocked, for_consensus=True) is None


def test_votes_do_not_survive_carry_or_drift_and_yaw_wraps(monkeypatch):
    search = Search(apartment())
    p = scan((0, 0, math.pi))
    q = scan((2.65, -0.78, 1.3))
    results = iter(
        [
            [0, 0, 0],
            [0.01, 0, 0],
            [0, 0, 3.13],
            [0.06, 0, -3.13],
            [0.12, 0, 3.13],
            [0.1, 0, -3.13],
            [0.11, 0, 3.14],
        ]
    )
    monkeypatch.setattr(search.locator, "search", lambda *a, **kw: next(results))
    monkeypatch.setattr(search.locator, "agreement", lambda *a: 0.95)

    def vote(t, points):
        assert search.update(t, points) is None
        search.job.result(timeout=5)
        return search.update(t + 0.1, points)

    try:
        assert search.update(0, q) is None
        assert vote(1, q) is None and vote(2, q) is None
        assert search.update(3, p) is None and not search.votes
        for t in range(4, 8):
            assert vote(t, p) is None
        assert near(vote(8, p), (0.11, 0, math.pi), 0.03, 0.02)
    finally:
        search.worker.shutdown()


def test_changed_obstacle_can_vote_without_passing_single_scan_threshold():
    # An asymmetric perimeter, with a partition present only on the saved map.
    angles = np.linspace(-math.pi, math.pi, 454, endpoint=False)
    r = (
        2
        + 0.35 * np.sin(3 * angles)
        + 0.3 * np.cos(5 * angles)
        + 0.2 * np.sin(2 * angles)
    )
    scans = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
    grid = np.zeros((151, 151), dtype=np.int8)
    x, y = np.round(scans.T / 0.04).astype(int) + 75
    grid[y, x] = 100
    grid[50:101, 85] = 100
    locator = Locator(Floor(grid, 0.04, [-3.02, -3.02], []))
    points = scans + np.random.default_rng(42).normal(0, 0.028, scans.shape)
    assert locator.search(points) is None
    assert near(locator.search(points, for_consensus=True), [0, 0, 0], 0.04, 0.03)
