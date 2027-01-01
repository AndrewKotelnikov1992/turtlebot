"""History from simulated Jetson boots and ROS state samples."""

import pytest
from usage_history import UsageHistory

START = 1_798_000_000


def state(x=0.0, **changes):
    return {
        "fw": True,
        "updating": False,
        "manual_fault": "",
        "odom_age": 0.05,
        "voltage": 15.0,
        "charging_likely": False,
        "map_session": "draft",
        "odom": [x, 0.0, 0.0],
        "odom_source": "wheel",
        "speed": [0.1, 0.0],
        "cmd": [0.1, 0.0],
        **changes,
    }


def test_restart_counts_each_boot_once_and_preserves_samples(tmp_path):
    history = UsageHistory(tmp_path, "first")
    history.observe(state(), START, 100)
    history.observe(state(0.1), START + 1, 101)
    history.flush()

    history = UsageHistory(tmp_path, "first")
    history.observe(state(0.3), START + 61, 161)
    history.observe(state(0.4), START + 62, 162)
    history.flush()

    history = UsageHistory(tmp_path, "second")
    history.observe(state(), START + 300, 10)
    history.observe(state(0.1), START + 301, 11)
    history.flush()
    view = history.snapshot(START + 301, 11)
    assert view["total_uptime_s"] == 173
    assert view["distance_m"] == pytest.approx(0.3)
    latest, previous = view["sessions"]
    assert latest["started_at"] == START + 290
    assert previous["started_at"] == START - 100
    assert [latest["uptime_s"], previous["uptime_s"]] == [11, 162]
    assert [latest["distance_m"], previous["distance_m"]] == pytest.approx([0.1, 0.2])
    assert [s[0] for s in view["samples"]] == [START, START + 61, START + 300]


def test_battery_sample_period_and_immediate_charging_transitions(tmp_path):
    history = UsageHistory(tmp_path, "first")
    for t, charging in [(0, False), (59, False), (60, False), (62, True), (65, False)]:
        history.observe(state(charging_likely=charging), START + t, 100 + t)
    history.flush()
    view = history.snapshot(START + 65, 165)
    assert view["samples"] == [
        [START, 50, 15.0, False],
        [START + 60, 50, 15.0, False],
        [START + 62, 50, 15.0, True],
        [START + 65, 50, 15.0, False],
    ]
    assert view["full_runtime_s"] is None
    assert view["remaining_s"] is None


def test_bad_power_readings_do_not_enter_graph(tmp_path):
    history = UsageHistory(tmp_path, "first")
    invalid = [
        None,
        {},
        state(fw=False),
        state(updating=True),
        state(odom_age=0.36),
        state(manual_fault="Нет данных питания"),
        state(voltage=None),
        state(voltage=float("nan")),
        state(voltage=10.9),
        state(voltage=17.1),
    ]
    for i, status in enumerate(invalid):
        history.observe(status, START + 60 * i, 100 + 60 * i)
    history.flush()
    assert history.snapshot(START + 600, 700)["samples"] == []


@pytest.mark.parametrize(
    "first, second, elapsed",
    [
        (state(), state(0.2, map_session="new-draft"), 1),
        (state(), state(0.59), 1),  # More than 0.55 m/s + 3 cm tolerance.
        (state(), state(0.2), 3),
        (state(), state(0.1, odom_source="slip"), 1),
        (state(), state(0.1, odom_age=1), 1),
        (
            state(speed=[0, 1], cmd=[0, 1]),
            state(odom=[0.02, 0, 1], speed=[0, 1], cmd=[0, 1]),
            1,
        ),
    ],
)
def test_no_mileage_for_discontinuities_or_rotation(tmp_path, first, second, elapsed):
    history = UsageHistory(tmp_path, "first")
    history.observe(first, START, 100)
    history.observe(second, START + elapsed, 100 + elapsed)
    history.flush()
    assert history.snapshot(START + elapsed, 100 + elapsed)["distance_m"] == 0


@pytest.mark.parametrize("moving", ["speed", "cmd"])
def test_distance_uses_both_coordinates_and_either_linear_signal(tmp_path, moving):
    history = UsageHistory(tmp_path, "first")
    motion = {"speed": [0, 0], "cmd": [0, 0]}
    motion[moving] = [0.1, 0]
    history.observe(state(**motion), START, 100)
    history.observe(state(odom=[0.06, 0.08, 0.0], **motion), START + 1, 101)
    history.flush()
    assert history.snapshot(START + 1, 101)["distance_m"] == pytest.approx(0.1)


def test_distance_accumulates_reverse_motion_but_never_bridges_lost_state(tmp_path):
    history = UsageHistory(tmp_path, "first")
    statuses = [
        state(),
        state(0.1),
        None,
        state(0.4),
        state(0.3, speed=[-0.1, 0], cmd=[-0.1, 0]),
    ]
    for t, status in enumerate(statuses):
        history.observe(status, START + t, 100 + t)
    history.flush()
    assert history.snapshot(START + 4, 104)["distance_m"] == pytest.approx(0.2)


def test_runtime_from_continuous_discharge(tmp_path):
    history = UsageHistory(tmp_path, "first")
    for minute in range(61):
        voltage = 13.2 + 0.036 * (90 - minute / 2)
        history.observe(state(voltage=voltage), START + 60 * minute, 100 + 60 * minute)
    history.flush()
    view = history.snapshot(START + 3600, 3700)
    assert view["full_runtime_s"] == pytest.approx(200 * 60, rel=0.1)
    assert view["remaining_s"] == pytest.approx(120 * 60, rel=0.15)


def test_disconnected_samples_are_not_a_discharge_curve(tmp_path):
    history = UsageHistory(tmp_path, "first")
    history.observe(state(voltage=16.44), START, 100)
    history.observe(state(voltage=15.36), START + 3600, 3700)
    history.flush()
    view = history.snapshot(START + 3600, 3700)
    assert view["full_runtime_s"] is None
    assert view["remaining_s"] is None


@pytest.mark.parametrize("interruption", ["reboot", "charging", "gap"])
def test_short_discharges_do_not_merge_across_interruptions(tmp_path, interruption):
    # Each side is only 10 minutes; incorrectly joining them would pass both
    # the 15 minute and 10 percentage point thresholds for a runtime estimate.
    history = UsageHistory(tmp_path, "first")
    for minute in range(11):
        history.observe(
            state(voltage=16.44 - 0.036 * minute),
            START + minute * 60,
            100 + minute * 60,
        )
    restart_at, uptime = START + 660, 760
    if interruption == "reboot":
        history = UsageHistory(tmp_path, "second")
        uptime = 10
    elif interruption == "charging":
        history.observe(state(voltage=16.08, charging_likely=True), START + 610, 710)
    else:
        restart_at += 180
        uptime += 180
    for minute in range(11):
        history.observe(
            state(voltage=16.08 - 0.036 * minute),
            restart_at + minute * 60,
            uptime + minute * 60,
        )

    view = history.snapshot(restart_at + 600, uptime + 600)
    assert view["full_runtime_s"] is None
    assert view["remaining_s"] is None
    if interruption != "charging":
        assert view["breaks"] == [11]


def test_charging_or_stale_telemetry_hides_only_remaining_time(tmp_path):
    history = UsageHistory(tmp_path, "first")
    for minute in range(21):
        history.observe(
            state(voltage=16.44 - 0.036 * minute),
            START + minute * 60,
            100 + minute * 60,
        )
    assert history.snapshot(START + 1200, 1300)["remaining_s"] is not None
    stale = history.snapshot(START + 1210, 1310)
    history.observe(state(voltage=15.72, charging_likely=True), START + 1211, 1311)
    charging = history.snapshot(START + 1211, 1311)
    for view in (stale, charging):
        assert view["full_runtime_s"] == 100 * 60
        assert view["remaining_s"] is None


def test_pruning_weekly_samples_keeps_lifetime_usage(tmp_path):
    history = UsageHistory(tmp_path, "first")
    history.observe(state(), START, 100)
    history.observe(state(0.1), START + 1, 101)
    history.flush()

    now = START + 8 * 86400
    history = UsageHistory(tmp_path, "second")
    history.observe(state(), now, 10)
    history.observe(state(0.2), now + 1, 11)
    history.flush()
    view = history.snapshot(now + 1, 11)
    assert view["since"] == START
    assert view["samples"] == [[now, 50, 15.0, False]]
    assert view["total_uptime_s"] == 112
    assert view["distance_m"] == pytest.approx(0.3)
    # Verify disk cleanup as well as filtering by the current graph window.
    assert history.snapshot(START, 11)["samples"] == []


def test_web_restart_respects_sampling_period_and_live_totals(tmp_path):
    history = UsageHistory(tmp_path, "first")
    history.observe(state(), START, 100)
    history = UsageHistory(tmp_path, "first")
    history.observe(state(), START + 20, 120)
    history.observe(state(0.1), START + 21, 121)
    for _ in range(2):
        view = history.snapshot(START + 21, 121)
        assert view["samples"] == [[START, 50, 15.0, False]]
        assert view["distance_m"] == pytest.approx(0.1)
        assert view["total_uptime_s"] == 121
        history.flush()


def test_remaining_runtime_uses_shutdown_threshold_and_live_reading(tmp_path):
    history = UsageHistory(tmp_path, "first")
    for minute in range(21):
        history.observe(
            state(voltage=16.44 - 0.036 * minute),
            START + 60 * minute,
            100 + 60 * minute,
        )
    history.observe(state(voltage=15.684), START + 1210, 1310)
    view = history.snapshot(START + 1210, 1310, target_percent=5)
    assert view["current"] == [69, 15.684, False]
    assert view["samples"][-1][1] == 70
    assert view["remaining_s"] == 64 * 60
    assert view["full_runtime_s"] == 100 * 60
