"""Physical scene regressions, optional on machines without the simulator."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

from robot_bringup.floor import Floor

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_scene import Physics, _walls


@pytest.fixture
def floor():
    return Floor(np.zeros((100, 100), np.int8), .04, [-2., -2.], [])


def test_wall_merging_is_lossless_in_ros_coordinates():
    cells = np.zeros((12, 17), np.int8)
    cells[2:10, 4:8] = 100
    cells[3:7, 8:16] = -1
    cells[6:7, 6:10] = 0
    grid = Floor(cells, .04, [-3., 1.7], [])
    drawn = np.zeros((14, 19), int)
    walls = list(_walls(grid))
    for x, y, rx, ry in walls:
        x0, y0 = np.rint(([x-rx, y-ry] - grid.origin) / grid.r).astype(int) + 1
        x1, y1 = np.rint(([x+rx, y+ry] - grid.origin) / grid.r).astype(int) + 1
        drawn[y0:y1, x0:x1] += 1
    np.testing.assert_array_equal(drawn, np.pad(~grid.free, 1, constant_values=True))
    assert len(walls) < 15


def test_scanner_pose_virtual_walls_and_limits():
    grid = np.zeros((100, 400), np.int8)
    grid[75, 12:45] = 100
    grid[:, :10] = -1
    world = Physics(Floor(grid, .04, [-1., -2.], []))
    world.reset((0., 0., 0.))
    scan = world.scan()
    assert scan.shape == (455,)
    assert scan[0] == pytest.approx(.6 - .0331, abs=.0001)
    assert scan[0] == pytest.approx(scan[-1])
    assert np.isinf(scan[227])
    world.reset((0., 0., math.pi / 2))
    assert world.scan()[227] == pytest.approx(1.0331, abs=.0001)
    assert world.data.site_xpos[0, 2] == pytest.approx(.08289, abs=.0001)
    world.advance(.2, 0., 6.)
    assert world.pose[1] == pytest.approx(1. - .039, abs=.002)
    assert world.contacts == 1 and world.contact_kind == "wall"


def test_drive_turn_encoder_and_repeatable_reset(floor):
    world = Physics(floor)
    trials = []
    for _ in range(2):
        world.reset((0., 0., 0.))
        assert world.data.time == 0.
        assert world.contacts == 0 and world.last_contact_kind is None
        v, omega = world.advance(.18, 0., 1.)
        assert v == pytest.approx(.18, abs=.015)
        assert abs(omega) < .01
        assert world.pose == pytest.approx((.18, 0., 0.), abs=.015)
        assert world.pose[0] < .18  # starts at rest, torque limited
        world.advance(0., 0., .3)
        world.advance(0., 1.3, 1.)
        assert world.wheels[0] < 0 < world.wheels[1]
        assert 1.0 < world.pose[2] < 1.32
        assert math.dist(world.pose[:2], (.18, 0.)) < .02
        assert not world.contacts
        trials.append(world.data.qpos.copy())
    np.testing.assert_allclose(*trials, atol=1e-10)


@pytest.mark.parametrize("kind", ["bar", "leg"])
def test_low_bar_is_invisible_but_both_obstacles_stop_robot(floor, kind):
    world = Physics(floor, [dict(kind=kind, x=.3, y=0., width=.04, depth=.4)])
    world.reset((0., 0., 0.))
    expected = 2.0331 if kind == "bar" else .3131
    assert world.scan()[227] == pytest.approx(expected, abs=.0001)
    world.advance(.18, 0., 2.5)
    assert world.pose[0] == pytest.approx(.241, abs=.002)
    assert world.contacts == 1 and world.contact_kind == kind
    world.advance(-.12, 0., 1.)
    assert world.contact_kind is None and world.last_contact_kind == kind
    assert world.pose[0] < .15
    world.advance(.18, 0., 1.5)
    assert world.contacts == 2
    world.reset((0., 0., 0.))
    assert world.contacts == 0 and world.last_contact_kind is None
    with pytest.raises(ValueError):
        world.reset((.3, 0., 0.))


def test_slippery_patch_separates_encoder_travel_from_real_motion(floor):
    patch = dict(kind="slippery", x=.15, y=0., yaw=math.pi/2, width=.4, depth=.45)
    world = Physics(floor, [patch])
    world.reset((0., 0., 0.))
    v, _ = world.advance(.18, 0., 1.)
    assert v > .16 and 0 < world.pose[0] < .08
    assert world.scan()[227] == pytest.approx(2.0331 - world.pose[0], abs=.001)
    assert not world.contacts
    world.reset((.7, 0., 0.))
    world.advance(.18, 0., 1.)
    assert world.pose[0] > .85


def test_centimetre_rug_can_lift_tyres_without_a_lidar_return(floor):
    rug = dict(kind="carpet", x=.65, y=0., width=.8, depth=.14)
    world = Physics(floor, [rug])
    world.reset((0., 0., 0.))
    assert world.scan()[227] > 2.
    world.advance(.18, 0., 2.)
    before = world.pose
    world.advance(.18, 0., .5)
    assert world.contacts == 1 and world.contact_kind == "carpet"
    assert world.pose[0] == pytest.approx(.233, abs=.003)
    assert math.dist(before[:2], world.pose[:2]) < .001
    assert min(world.wheels) > .16
    for side in ("left", "right"):
        assert world.data.geom(side).xpos[2] > .0341
    # A strip below the 8.5 mm belly and between the tyres is passable.
    low = Physics(floor, [dict(rug, height=.007)])
    low.reset((0., 0., 0.))
    low.advance(.18, 0., 2.5)
    assert low.contacts == 0 and low.pose[0] > .4


def test_mirror_is_solid_and_only_its_returns_drop_out(floor):
    mirror = dict(kind="mirror", x=.3, y=0., width=.04, depth=.6, seed=13)
    world = Physics(floor, [mirror])
    world.reset((0., 0., 0.))
    first = world.scan()
    mask = world.mirror_hits.copy()
    assert mask[227] and not mask[0]
    np.testing.assert_array_equal(first[~mask], world.raw_ranges[~mask])
    assert 0 < np.isinf(first[mask]).sum() < mask.sum()
    assert world.raw_ranges[227] == pytest.approx(.3131, abs=.0001)
    assert not np.array_equal(first, world.scan())
    world.reset((0., 0., 0.))
    np.testing.assert_array_equal(first, world.scan())
    blind = Physics(floor, [dict(mirror, dropout=1)])
    blind.reset((0., 0., 0.))
    assert np.isinf(blind.scan()[227])
    blind.advance(.18, 0., 2.)
    assert blind.contacts == 1 and blind.contact_kind == "mirror"
    assert blind.pose[0] < .242


def test_reflection_follows_rotated_face_and_retains_true_distance(floor):
    mirror = dict(kind="mirror", x=.5, y=0., width=.04, depth=.8,
                  yaw=-math.pi/4, dropout=0., reflect=1.)
    # +X meets the -45° face, then travels along +Y to the near side of a leg.
    hit_x = .5 - .02*math.sqrt(2)
    target = dict(kind="leg", x=hit_x, y=1., width=.08)
    world = Physics(floor, [mirror, target])
    world.reset((0., 0., 0.))
    scan = world.scan()
    assert world.mirror_hits[227]
    assert world.raw_ranges[227] == pytest.approx(hit_x + .0331, abs=.0001)
    assert scan[227] == pytest.approx(hit_x + .0331 + .96, abs=.0001)
    assert scan[0] == pytest.approx(2. - .0331, abs=.0001)


def test_second_mirror_and_long_reflected_paths_are_missing(floor):
    front = dict(kind="mirror", x=.3, y=0., width=.04, depth=.8, dropout=0., reflect=1.)
    world = Physics(floor, [front, dict(front, x=-.6, reflect=0.)])
    world.reset((0., 0., 0.))
    assert math.isinf(world.scan()[227])
    assert world.raw_ranges[227] == pytest.approx(.3131, abs=.0001)
    # Each leg is within 10 m but the entire optical path is longer.
    long = Physics(Floor(np.zeros((100, 350), np.int8), .04, [-5., -2.], []),
                   [dict(front, x=3.)])
    long.reset((0., 0., 0.))
    assert math.isinf(long.scan()[227])
    assert long.raw_ranges[227] == pytest.approx(3.0131, abs=.0001)


def test_mixed_mirror_outputs_use_one_reproducible_draw_per_hit(floor):
    mirror = dict(kind="mirror", x=.3, y=0., width=.04, depth=1., seed=3,
                  dropout=.5, reflect=.45)
    world = Physics(floor, [mirror])
    world.reset((0., 0., 0.))
    trial = world.scan()
    hits = world.mirror_hits
    expected = np.random.default_rng(3).random(hits.sum())
    actual, raw = trial[hits], world.raw_ranges[hits]
    np.testing.assert_array_equal(np.isinf(actual), expected < .5)
    np.testing.assert_array_equal(actual == raw, expected >= .95)
    np.testing.assert_array_equal(np.isfinite(actual) & (actual > raw),
                                  (expected >= .5) & (expected < .95))
    world.reset((0., 0., 0.))
    np.testing.assert_array_equal(world.scan(), trial)


def test_reject_invalid_scene_and_commands(floor):
    with pytest.raises(ValueError):
        Physics(floor, [dict(kind="leg", x=1., y=1., width=-1)])
    with pytest.raises(ValueError):
        Physics(floor, [dict(kind="mirror", x=1., y=1., width=.2, depth=.1, dropout=2)])
    with pytest.raises(ValueError):
        Physics(floor, [dict(kind="mirror", x=1., y=1., width=.2, depth=.1,
                             dropout=.6, reflect=.5)])
    world = Physics(floor)
    with pytest.raises(ValueError):
        world.reset((5., 0., 0.))
    world.reset((0., 0., 0.))
    with pytest.raises(ValueError):
        world.advance(0., math.nan)
    with pytest.raises(ValueError):
        world.advance(0., 0., 0.)
