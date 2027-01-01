"""Private-map evaluation tests use only generated trinary grids."""
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

from mj_apartment_eval import (Apartment, BASE_DIM, BEAMS, Controller, Physics,
                               command, episode, evaluate, observation, pairs)
from mj_ppo import Policy
from robot_bringup.floor import Floor


@pytest.fixture
def apartment(tmp_path):
    image = np.full((90, 110), 254, dtype=np.uint8)
    image[:, 55] = 205  # Unknown seam between two otherwise open rooms.
    Image.fromarray(image).save(tmp_path / "rooms.pgm")
    spec = tmp_path / "rooms.yaml"
    spec.write_text("image: rooms.pgm\nmode: trinary\nresolution: 0.04\n"
                    "origin: [-2.22, -1.8, 0]\nfree_thresh: 0.196\noccupied_thresh: 0.65\n")
    return Apartment(spec)


def test_sampling_is_repeatable_and_never_uses_unknown_shortcuts(apartment):
    cases = pairs(apartment.floor, 20, 42)
    assert cases == pairs(apartment.floor, 20, 42)
    assert cases != pairs(apartment.floor, 20, 43)
    assert {start[0] > 0 for start, _ in cases} == {True, False}
    for start, goal in cases:
        assert start[0] * goal[0] > 0
        assert .55 - 1e-8 <= np.linalg.norm(np.subtract(start[:2], goal)) <= 2. + 1e-8
        assert not apartment.collision(start)
        assert not apartment.collision((*goal, start[2]))


def test_rejects_empty_or_too_small_task_bank():
    for width in (6, 18):
        tiny = Floor(np.zeros((width, width)), .04, [0., 0.], [])
        with pytest.raises(ValueError):
            pairs(tiny, 1, 0)


def test_encoding_angles_normalisation_and_command_slew():
    ranges = np.full(BEAMS, np.inf)
    ranges[[0, -1, 227]] = [.8, .6, .2]
    frame = observation(ranges, (0., 0., np.pi / 2), (1., 0.), (.1, 1.),
                        (-.1, -.2), (.3, -.5), np.zeros(4))
    assert frame.shape == (105,) and frame.dtype == np.float32
    assert np.flatnonzero(frame[:96]).tolist() == [0, 48]
    np.testing.assert_allclose(frame[[0, 48]], [.7, .9])
    np.testing.assert_allclose(frame[96:], [0., -1., .5, .5, .7, -.5, -.14, 1.5, -.35],
                               atol=1e-6)
    assert command([1., 0.], (0., 0.)) == (.035, 0.)
    assert command([1., -1.], (0., 0.)) == (0., -.16)
    assert command([-1., 0.], (0., 0.)) == (-.035, 0.)


def test_checkpoint_and_three_frame_history_reset(tmp_path):
    checkpoint = tmp_path / "test.pt"
    base = Policy(BASE_DIM * 3, 16)
    torch.save(dict(model=base.state_dict(), steps=40, obs_dim=BASE_DIM,
                    config={"hidden": 16, "history": 3}), checkpoint)
    policy = Controller(checkpoint)
    frame = np.ones(BASE_DIM, np.float32)
    policy(frame, True)
    policy(2 * frame, False)
    assert policy.stack[0, ::BASE_DIM].tolist() == [1., 1., 2.]
    action = policy(3 * frame, True)
    assert policy.stack[0, ::BASE_DIM].tolist() == [3., 3., 3.]
    with torch.inference_mode():
        assert action == pytest.approx(base(policy.stack)[0].tolist())


def straight(frame, reset):
    return [1., 0.]


@pytest.mark.parametrize("drive", ["train", "pid"])
def test_visible_leg_veto_and_invisible_contact(drive):
    floor = Floor(np.zeros((100, 100), np.int8), .04, [-2., -2.], [])
    args = (straight, (0., 0., 0.), (.85, 0.), 42, drive)
    clear = episode(Physics(floor), *args)
    assert clear["status"] == "success"
    assert clear["path_m"] >= .70 and clear["final_m"] < .145

    def approach(kind):
        world = Physics(floor, [dict(kind=kind, x=.3, y=0., width=.04, depth=.4)])
        return episode(world, *args)

    leg = approach("leg")
    assert leg["status"] != "success" and leg["shield"] > 0 and not leg["contacts"]
    bar = approach("bar")
    assert bar["status"] == "stuck" and bar["contacts"] and not bar["shield"]
    assert .23 < bar["path_m"] < .25


def test_evaluate_all_cases_without_exporting_poses(apartment):
    stream = io.StringIO()
    result = evaluate(apartment, straight, count=3, seed=3, max_steps=2, records=stream)
    assert result["episodes"] == result["timeout"] == 3
    assert result["frames"] == 6 and not result["collision"]
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(rows) == 3
    assert all(r["status"] == "timeout" and not set(r) & {"pose", "start", "goal"} for r in rows)


def test_invalid_action_never_moves_the_simulator(apartment):
    engine = Physics(apartment.floor)
    start, goal = pairs(apartment.floor, 1, 0)[0]
    row = episode(engine, lambda obs, reset: [np.nan, 0.], start, goal, 2)
    assert row["status"] == "invalid" and row["path_m"] == 0.
