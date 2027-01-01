"""Low-battery policy and autonomous alerts with a fully simulated robot."""

import fcntl
import time
from contextlib import contextmanager
from types import SimpleNamespace

import home_api
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

LOW = {"fw": True, "odom_age": 0.05, "voltage": 13.38}  # 5%


@pytest.mark.parametrize("volts, percent", [(13.38, 5), (13.34, 4), (13.18, 0)])
def test_confirm_then_one_minute_countdown(monkeypatch, volts, percent):
    battery = home_api.BatteryShutdown(True)
    status = {**LOW, "voltage": volts}
    assert home_api.voltage_to_battery_percent(volts) == percent
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(home_api, "time", clock)
    for now in range(3):
        assert not battery.observe(now, status, volts)
        assert battery.alert is None
    now = 3
    assert not battery.observe(now, status, volts)
    alert = battery.state()["shutdown_id"]
    assert alert and battery.state()["shutdown_in"] == 60
    for now in range(4, 63):
        assert not battery.observe(now, status, volts)
        assert battery.state()["shutdown_id"] == alert
        assert battery.state()["shutdown_in"] == 63 - now
    now = 63
    assert battery.observe(now, status, volts)
    assert battery.state()["shutdown_in"] == 0


@pytest.mark.parametrize(
    "change, raw, now",
    [
        ({"voltage": 13.42}, 13.38, 4),  # 6% in either source
        ({}, 13.42, 4),
        ({"voltage": None}, 13.38, 4),
        ({"voltage": "13.38"}, 13.38, 4),
        ({}, None, 4),
        ({}, "13.38", 4),
        ({}, {}, 4),
        ({}, float("nan"), 4),
        ({"odom_age": "0.05"}, 13.38, 4),
        ({"odom_age": 0.36}, 13.38, 4),
        ({"fw": False}, 13.38, 4),
        ({"updating": True}, 13.38, 4),
        ({"charging_likely": True}, 13.38, 4),
        ({}, 13.38, 65),  # no samples for longer than the entire countdown
    ],
)
def test_interrupted_countdown_requires_new_confirmation(change, raw, now):
    battery = home_api.BatteryShutdown(True)
    for t in range(4):
        battery.observe(t, LOW, 13.38)
    old = battery.alert
    assert old
    assert not battery.observe(now, {**LOW, **change}, raw)
    assert not battery.alert
    for t in range(now + 1, now + 5):
        assert not battery.observe(t, LOW, 13.38)
    assert battery.alert and battery.alert[0] != old[0]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    robot = SimpleNamespace(
        status=LOW.copy(),
        raw=13.38,
        calls=[],
        on_stop=lambda: None,
        accepted=True,
        fail_latch=False,
    )

    def rpc(op):
        robot.calls.append(op)
        if op == "stop":
            robot.on_stop()
            return {}
        assert op == "state"
        return robot.status.copy()

    def voltage():
        robot.calls.append("pwr")
        return robot.raw

    def poweroff():
        robot.calls.append("poweroff")
        return robot.accepted

    def send(line):
        robot.calls.append(line)
        if line == "SHUTDOWN" and robot.fail_latch:
            raise OSError("ESP32 disconnected")
        return True

    monkeypatch.setattr(home_api, "DATA", tmp_path)
    monkeypatch.setattr(home_api, "CODE", tmp_path / "code")
    monkeypatch.setattr(home_api, "rpc", rpc)
    monkeypatch.setattr(home_api, "play", robot.calls.append)
    monkeypatch.setattr(home_api, "MONITOR_INTERVAL", 0.01)
    monkeypatch.setattr(home_api, "LOW_CONFIRM", 0.025)
    monkeypatch.setattr(home_api, "SHUTDOWN_DELAY", 0.08)

    @contextmanager
    def connect():
        app = FastAPI()
        home_api.install(app, send, battery_voltage=voltage, poweroff=poweroff)
        with TestClient(app) as client:
            code = home_api.CODE.read_text().strip()
            assert client.post("/api/pair", json={"code": code}).is_success
            yield client

    def advance(samples):
        target = robot.calls.count("pwr") + samples
        wait_for(lambda: robot.calls.count("pwr") >= target)

    robot.connect = connect
    robot.advance = advance
    return robot


def wait_for(predicate):
    end = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < end, "Battery monitor did not reach expected state"
        time.sleep(0.005)


def test_enabled_by_default_and_persisted(rig):
    rig.status["voltage"] = 15
    with rig.connect() as client:
        assert client.get("/api/home").json()["auto_shutdown"] is True
        op = {"op": "auto_shutdown"}
        assert client.post("/api/home", json={**op, "on": "false"}).status_code == 400
        assert client.post("/api/home", json={**op, "on": False}).is_success
    rig.status.update(LOW)
    with rig.connect() as client:
        assert client.get("/api/home").json()["auto_shutdown"] is False
        rig.advance(15)
        assert home_api.ALARM_RED not in rig.calls and "poweroff" not in rig.calls
        assert client.post("/api/home", json={**op, "on": True}).is_success
    with rig.connect() as client:
        assert client.get("/api/home").json()["auto_shutdown"] is True


@pytest.mark.parametrize("recovery", ["charging", "voltage"])
def test_alert_and_one_time_cancellation(rig, monkeypatch, recovery):
    monkeypatch.setattr(home_api, "SHUTDOWN_DELAY", 5)
    monkeypatch.setattr(home_api, "ALARM_SOUND_INTERVAL", 0.1)
    rig.status["voltage"] = 15
    with rig.connect() as client:
        assert client.post("/api/home", json={"op": "lamp", "on": True}).is_success
        rig.status.update(LOW)
        wait_for(lambda: "SET_LED 0 off" in rig.calls)
        wait_for(lambda: rig.calls.count("battery") >= 2)
        assert rig.calls.index(home_api.ALARM_RED) < rig.calls.index("SET_LED 0 off")
        status = client.get("/api/home").json()
        assert status["battery_percent"] == 5
        alert = status["shutdown_id"]
        assert alert
        cancel = {"op": "cancel_shutdown", "id": alert}
        assert client.post("/api/home", json=cancel).is_success
        wait_for(lambda: rig.calls.count("SET_LED 255 white") == 2)
        assert client.post("/api/home", json=cancel).status_code == 409
        rig.status["voltage"] = rig.raw = 13.42  # 6% rebound is not a recharge
        rig.advance(3)
        rig.status.update(LOW)
        rig.raw = 13.38
        rig.advance(9)
        assert client.get("/api/home").json()["shutdown_id"] is None
        if recovery == "charging":
            rig.status["charging_likely"] = True
        else:
            rig.status["voltage"] = rig.raw = 13.49  # 8%
        rig.advance(3)
        previous = rig.calls.count(home_api.ALARM_RED)
        rig.status = LOW.copy()
        rig.raw = 13.38
        wait_for(lambda: rig.calls.count(home_api.ALARM_RED) > previous)
        new = client.get("/api/home").json()["shutdown_id"]
        assert new and new != alert
        assert client.post("/api/home", json=cancel).status_code == 409
        assert "poweroff" not in rig.calls


def test_ota_lock_then_single_poweroff_without_browser_polling(rig):
    with (home_api.DATA / "mcu.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        with rig.connect():
            wait_for(lambda: rig.calls.count(home_api.ALARM_RED) >= 2)
            assert "stop" not in rig.calls and "poweroff" not in rig.calls
            fcntl.flock(guard, fcntl.LOCK_UN)
            wait_for(lambda: "SHUTDOWN" in rig.calls)
            rig.advance(15)
    important = {"stop", "state", "pwr", "poweroff", "SHUTDOWN"}
    events = [event for event in rig.calls if event in important]
    i = events.index("stop")
    assert events[i : i + 5] == ["stop", "state", "pwr", "poweroff", "SHUTDOWN"]
    assert events.count("poweroff") == events.count("SHUTDOWN") == 1


def test_esp32_error_does_not_repeat_accepted_linux_shutdown(rig):
    rig.fail_latch = True
    with rig.connect() as client:
        wait_for(lambda: "SHUTDOWN" in rig.calls)
        rig.advance(20)
        assert rig.calls.count("poweroff") == rig.calls.count("SHUTDOWN") == 1
        assert client.post("/api/home", json={"op": "explore"}).status_code == 409


@pytest.mark.parametrize("reason", ["charging", "raw_lost", "rejected"])
def test_recheck_before_shutdown_and_no_latch_on_failure(rig, reason):
    def after_stop():
        if reason == "charging":
            rig.status["charging_likely"] = True
        elif reason == "raw_lost":
            rig.raw = None
        else:
            rig.accepted = False

    rig.on_stop = after_stop
    with rig.connect():
        wait_for(lambda: "stop" in rig.calls)
        rig.advance(4)
        assert ("poweroff" in rig.calls) == (reason == "rejected")
        assert "SHUTDOWN" not in rig.calls
