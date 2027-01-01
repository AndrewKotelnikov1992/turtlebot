"""The learner never talks to a real robot or gets access to simulator state."""
import io
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

from mj_release import Drive, MODES, ORIGIN, Physics, Policy, compare, episode, room


def test_first_visit_and_unseen_state_fallback():
    policy = Policy()
    state = (0, 0, 0)
    assert policy.choose(state) == 0
    policy.update([(state, 1), (state, 1)], 1.)
    policy.update([(state, 1)], -.5)
    assert policy.n[state, 1] == 2
    assert policy.q[state][1] == .25
    assert policy.choose(state) == 1
    assert policy.choose((1, 0, 0)) == 0


@pytest.mark.parametrize("mode", MODES)
def test_obstacle_in_reserved_distance_rejects_all_policies(mode):
    sim = Physics(room(), [dict(kind="leg", x=-.35, y=0., width=.03)])
    result, history = episode(sim, ORIGIN, Drive(), mode, Policy())
    assert result["status"] == "rear_guard"
    assert result["stop_s"] == 0
    assert result["peak_mm"] < .01
    assert not history


def test_stall_is_terminal_and_reset_clears_delayed_commands():
    sim = Physics(room())
    drive = Drive(255, 15, 2)
    result, history = episode(sim, ORIGIN, drive, "learned", Policy())
    assert result["status"] == "stall" and history
    assert .9 <= result["stop_s"] <= 1.1
    assert result["peak_mm"] < .01
    assert drive.pwm == (0, 0)
    result, _ = episode(sim, ORIGIN, Drive(60, 15, 1), "fixed")
    assert result["status"] == "ok"
    assert 24 <= result["final_mm"] <= result["peak_mm"] <= 42


def test_evaluation_is_paired_and_independent_of_training_length():
    cohorts = []
    for train in (1, 3):
        records = io.StringIO()
        stats = compare(42, train, 2, room(), ORIGIN, records)
        rows = [json.loads(line) for line in records.getvalue().splitlines()]
        assert len(rows) == 2 * len(MODES)
        assert all(sum(counts.values()) == 2 for counts in stats["results"].values())
        for i in range(2):
            trials = [r for r in rows if r["case"] == i]
            assert {r["mode"] for r in trials} == set(MODES)
            assert len({(r["grip"], r["start_pwm"], r["rolling_pwm"], r["delay_steps"])
                        for r in trials}) == 1
        cohorts.append([r for r in rows if r["mode"] != "learned"])
    assert cohorts[0] == cohorts[1]


def test_braking_distance_after_stop_counts_toward_overrun():
    # Deliberately outside the training envelope (400 ms command latency).
    result, _ = episode(Physics(room()), ORIGIN, Drive(60, 12, 8), "bounded")
    assert result["status"] == "overrun"
    assert result["peak_mm"] > 42
