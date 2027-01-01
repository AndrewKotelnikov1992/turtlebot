"""Sensor signs, time windows and mandatory controls for impact inference."""
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_impact import DT, PITCH, TRACK, align, decide, evaluate, scenarios, score, signals, simulate


def test_quartet_has_symmetric_low_feet_and_shared_drive():
    scene = scenarios(12, 42)
    assert scene["boxes"] == pytest.approx(scenarios(12, 42)["boxes"])
    for k in ("speed", "grip", "offset"):
        assert not np.ptp(scene[k].reshape(-1, 4), axis=1).any()
        assert np.ptp(scene[k]) > 0
    boxes = scene["boxes"].reshape(-1, 4, 5)
    assert np.allclose(boxes[:, 0, 1], -boxes[:, 1, 1])
    assert (boxes[:, 0, 1] > boxes[:, 0, 3]).all()
    assert (boxes[:, 2:, 1] == 0).all()
    assert np.all(boxes[:, :, 4] == [2, 2, 2, 0])
    with pytest.raises(ValueError):
        scenarios(5, 42)


def packet(left, right, yaw):
    return [yaw, .5*(left+right)*PITCH/DT, (right-left)*PITCH/(TRACK*DT), 0., 0.]


def test_encoder_rate_drop_is_relative_to_previous_rates_not_absolute_difference():
    # Pre-existing asymmetry. The left encoder still runs faster after the
    # hit, but its relative rate loss is larger by one tick.
    movie = np.array([[packet(11, 8, .01), packet(11, 8, .02), packet(8, 6, .03)]])
    result = signals(movie, np.array([2]), 0, 1)
    assert result["drop_diff_ticks"][0] == 1
    assert result["left_drop_mm_s"][0] == pytest.approx(3 * 1000*PITCH/DT)
    assert result["right_drop_mm_s"][0] == pytest.approx(2 * 1000*PITCH/DT)
    assert result["yaw_residual_deg"][0] == pytest.approx(np.degrees(.01 + 2*PITCH/TRACK))
    # No contact label is needed to obtain the side.
    movie[:, :, 3] = 1.
    assert signals(movie, np.array([2]), 0, 1)["drop_diff_ticks"][0] == 1


def test_angle_wrap_and_no_deviation_from_encoder_prediction():
    yaw = 2*PITCH/TRACK
    start = np.pi - yaw/2
    raw = np.array([[packet(7, 7, start), packet(7, 7, start),
                     packet(4, 6, -np.pi + yaw/2)]])
    result = signals(raw, np.array([2]), 0, 1)
    assert result["body_yaw_deg"][0] == pytest.approx(np.degrees(yaw))
    assert decide(result["yaw_residual_deg"], .2).tolist() == [0]


def test_wrong_decisions_abstention_deadband_and_center_false_calls():
    pred = decide(np.array([.21, -.3, 0., .2, -.2, -1.]), .2)
    assert pred.tolist() == [1, -1, 0, 0, 0, -1]
    result = score(pred, np.array([1, 1, -1, 0, 0, 0]))
    assert (result["correct"], result["wrong"], result["abstain"]) == (1, 2, 3)
    assert result["accuracy_if_decided"] == .3333
    assert score(np.array([0]), np.array([1]))["accuracy_if_decided"] is None


def test_timing_of_clear_reference_and_full_quartet_exclusion():
    movie = np.zeros((8, 8, 5))
    movie[:3, 3, 3] = 1
    movie[4:6, 4, 3] = 1  # missing central collision
    first, valid = align(movie)
    assert valid.tolist() == [True]*4 + [False]*4
    assert first[3] == first[0] == 3
    out = io.StringIO()
    summary = evaluate(scenarios(8, 3), movie, .2, out)
    assert summary["valid_quartets"] == summary["excluded_quartets"] == 1
    rows = [json.loads(row) for row in out.getvalue().splitlines()]
    assert all(r["window_start"] == 2 for r in rows if r["window"] == "grid_100ms")
    assert all(r["window_start"] == 3 for r in rows if r["window"] == "impact_100ms")
    assert summary["windows"]["impact_50ms"]["wheel"]["sides"]["abstain"] == 2
    movie[3, 3, 3] = 1  # unexpected hit in the remaining clear control
    with pytest.raises(ValueError):
        evaluate(scenarios(8, 3), movie, .2)


def test_real_straight_collision_geometry_on_cpu():
    scene = scenarios(16, 42)
    movie = simulate(scene, "cpu")
    result = evaluate(scene, movie, .2)
    assert result["valid_quartets"] == 4
    method = result["windows"]["impact_100ms"]["wheel"]
    assert method["sides"]["correct"] >= 4
    assert method["clear"]["wrong"] == 0
    assert method["left"]["left"] == method["right"]["right"]


def test_online_detection_uses_observations_only():
    from mj_impact import replay_online
    n = 3
    # Driving forward, then the axle stops while one wheel keeps spinning.
    t = np.arange(1, 13)
    observed = np.zeros((n, len(t), 5))
    observed[:, :, 1] = .15
    observed[:, :, 3] = .15 * DT * t
    observed[:2, 6:, 3] = observed[:2, 5:6, 3]
    observed[:2, 6:, 1] = .04
    observed[0, 6:, 2] = .15
    observed[1, 6:, 2] = -.15
    out = replay_online(np.full(n, .15), observed)
    assert not out[:, :3].any()
    assert out[:, 3, 1].tolist() == [1, -1, 0]
    assert not out[2].any()
