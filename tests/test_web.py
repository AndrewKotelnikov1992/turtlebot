import json
import os
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import home_api
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


@pytest.fixture
def api(tmp_path, monkeypatch):
    calls = []

    def fake(op, **args):
        calls.append((op, args))
        if op == "manual":
            return {"session": "abc"}
        return {}

    monkeypatch.setattr(home_api, "DATA", tmp_path)
    monkeypatch.setattr(home_api, "CODE", tmp_path / "code")
    monkeypatch.setattr(home_api, "rpc", fake)
    app = FastAPI()

    def send(line):
        calls.append(("uart", line))
        return app.state.connected

    app.state.connected = True
    home_api.install(app, send)
    with TestClient(app) as client:
        yield client, calls


def pair(client):
    assert not (os.stat(home_api.CODE).st_mode & 0o077)
    assert client.post(
        "/api/pair", json={"code": home_api.CODE.read_text().strip()}
    ).is_success


def test_access(api):
    client, calls = api
    assert client.get("/api/home").status_code == 401
    assert client.post("/api/home", json={"op": "go"}).status_code == 401
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/drive"):
        pass
    pair(client)
    assert client.get("/api/home").is_success
    assert client.post("/api/home", json={"op": "manual"}).status_code == 400
    assert (
        client.post(
            "/api/home", json={"op": "go"}, headers={"Origin": "http://elsewhere"}
        ).status_code
        == 403
    )
    assert calls == [("state", {})]


def test_quick_actions_access_and_validation(api):
    client, calls = api
    url = "/api/quick-actions"
    update = {"slot": 0, "action": "find"}
    assert client.post(url, json=update).status_code == 401
    pair(client)
    foreign = {"Origin": "http://elsewhere"}
    assert client.post(url, json=update, headers=foreign).status_code == 403
    for body in (
        {},
        {"slot": 0},
        {**update, "extra": True},
        *({**update, "slot": i} for i in (-1, 8, True, 1.0, "0", None)),
        *({**update, "action": a} for a in ("explore", "", False, [], {})),
        {"initial": "lamp"},
        {"initial": [None] * 3},
        {"initial": [None] * 5},
        {"initial": [None] * 9},
        {"initial": [None] * 7 + ["explore"]},
        {"initial": ["lamp", "go", "find", None]},
        {"initial": [None] * 4, **update},
    ):
        assert client.post(url, json=body).status_code == 400, body
    assert client.get("/api/home").json()["quick_actions"] is None
    assert not (home_api.DATA / "quick-actions.json").exists()
    assert all(op == "state" for op, _ in calls)


@pytest.mark.parametrize("legacy", [True, False])
def test_quick_actions_import_only_once_and_persist(api, legacy):
    client, calls = api
    pair(client)
    url = "/api/quick-actions"
    original = ["lamp", "find", "reboot", "shutdown", None, None, None, None]
    if not legacy:
        original[-1] = "stop"
    initial = original[:4] if legacy else original
    assert client.post(url, json={"initial": initial}).json() == {
        "quick_actions": original
    }
    assert (home_api.DATA / "quick-actions.json").is_file()
    app = FastAPI()
    home_api.install(app, lambda line: pytest.fail(line))
    with TestClient(app) as phone:
        pair(phone)
        assert phone.get("/api/home").json()["quick_actions"] == original
        for i in range(8):
            cleared = phone.post(url, json={"slot": i, "action": None})
            expected = [None] * (i + 1) + original[i + 1 :]
            assert cleared.json()["quick_actions"] == expected
        assert phone.get("/api/home").json()["quick_actions"] == [None] * 8
        # A stale browser must not refill a deliberately cleared toolbar.
        stale = phone.post(url, json={"initial": initial})
        assert stale.json() == {"quick_actions": [None] * 8}
    assert all(op == "state" for op, _ in calls)


def test_quick_actions_expand_saved_layout_on_next_edit(api):
    client, calls = api
    pair(client)
    path = home_api.DATA / "quick-actions.json"
    original = ["find", None, "lamp", "reboot"]
    path.write_text(json.dumps(original))
    assert client.get("/api/home").json()["quick_actions"] == original + [None] * 4
    assert json.loads(path.read_text()) == original
    response = client.post("/api/quick-actions", json={"slot": 7, "action": "stop"})
    expected = original + [None, None, None, "stop"]
    assert response.json()["quick_actions"] == expected
    assert json.loads(path.read_text()) == expected
    assert all(op == "state" for op, _ in calls)


def test_quick_actions_concurrent_slot_updates(api):
    client, calls = api
    pair(client)
    actions = ["reboot", "lamp", "shutdown", "find", None, "stop", "find", "stop"]
    ready = Barrier(len(actions), timeout=5)

    def assign(i):
        ready.wait()
        body = {"slot": i, "action": actions[i]}
        result = client.post("/api/quick-actions", json=body)
        assert result.json()["quick_actions"][i] == actions[i]

    with ThreadPoolExecutor(max_workers=len(actions)) as pool:
        list(pool.map(assign, range(len(actions))))
    assert client.get("/api/home").json()["quick_actions"] == actions
    assert all(op == "state" for op, _ in calls)


def test_quick_actions_failed_save_keeps_previous_settings(api, monkeypatch):
    client, _ = api
    pair(client)
    url = "/api/quick-actions"
    path = home_api.DATA / "quick-actions.json"
    assert client.post(url, json={"slot": 2, "action": "lamp"}).is_success
    previous = path.read_bytes()
    replace = Path.replace

    def fail_write(source, target):
        if target == path:
            raise OSError("read-only filesystem")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_write)
    assert client.post(url, json={"slot": 2, "action": "find"}).status_code == 503
    assert path.read_bytes() == previous
    assert client.get("/api/home").json()["quick_actions"][2] == "lamp"


def test_release_and_stop(api):
    client, calls = api
    pair(client)
    with client.websocket_connect("/drive") as ws:
        ws.send_json(dict(ws.receive_json(), held=True, velocity=[0.1, 0]))
        ws.send_json(dict(ws.receive_json(), held=True, velocity=[0.12, 0]))
        ws.send_json(dict(ws.receive_json(), held=False))
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert calls[-1] == (
        "manual",
        {"session": "abc", "velocity": [0, 0], "release": True},
    )
    with client.websocket_connect("/drive") as ws:
        msg = ws.receive_json()
        assert client.post("/api/home", json={"op": "stop"}).is_success
        ws.send_json(dict(msg, held=True, velocity=[0.1, 0]))
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert calls[-1] == ("stop", {})


def test_audio_files():
    for name in set(home_api.SOUNDS.values()):
        with wave.open(str(home_api.ROOT / "music" / (name + ".wav"))) as snd:
            assert 0.25 < snd.getnframes() / snd.getframerate() < 0.9


def test_power_and_map_blocked_while_updating(api, monkeypatch):
    import fcntl

    client, _ = api
    pair(client)
    with (home_api.DATA / "mcu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for action in ("/api/reboot", "/api/shutdown"):
            assert client.post(action).status_code == 409
    monkeypatch.setattr(home_api, "rpc", lambda op: {"updating": True})
    assert client.post("/api/home", json={"op": "load"}).status_code == 409


@pytest.mark.parametrize(
    "voltage, percent",
    [(None, None), (12.9, 0), (13.2, 0), (15.0, 50), (16.72, 98), (16.9, 100)],
)
def test_home_battery_percent(api, monkeypatch, voltage, percent):
    client, _ = api
    pair(client)
    monkeypatch.setattr(home_api, "rpc", lambda op: {"voltage": voltage})
    data = client.get("/api/home").json()
    assert data["battery_percent"] == percent
    assert data["voltage"] == voltage


def test_manual_lamp(api):
    client, calls = api
    pair(client)

    def switch(on):
        return client.post("/api/home", json={"op": "lamp", "on": on})

    assert switch("false").status_code == 400
    assert switch(True).json() == {
        "manual": True,
        "on": True,
        "auto": False,
        "level": None,
    }
    client.app.state.connected = False
    assert switch(False).status_code == 503
    assert client.get("/api/home").json()["light"]["on"]
    client.app.state.connected = True
    assert not switch(False).json()["on"]
    assert [line for op, line in calls if op == "uart"] == [
        "SET_LED 255 white",
        "SET_LED 0 off",
        "SET_LED 0 off",
    ]


def test_lamp_pauses_and_resumes_camera(monkeypatch, tmp_path):
    monkeypatch.setattr(home_api, "LIGHT_INTERVAL", 0.015)
    monkeypatch.setattr(home_api, "DATA", tmp_path)
    monkeypatch.setattr(home_api, "CODE", tmp_path / "code")
    monkeypatch.setattr(home_api, "rpc", lambda op: {})
    monkeypatch.setattr(home_api, "brightness", lambda: 0)
    sent = []
    app = FastAPI()
    home_api.install(app, lambda line: sent.append(line) or True)
    with TestClient(app) as client:
        pair(client)
        assert client.post("/api/home", json={"op": "lamp", "on": True}).is_success
        assert client.post("/api/home", json={"op": "light", "auto": True}).json()[
            "manual"
        ]
        monkeypatch.setattr(home_api, "brightness", lambda: 200)
        time.sleep(0.12)
        assert sent == ["SET_LED 255 white"]
        assert client.post("/api/home", json={"op": "lamp", "on": False}).json()["auto"]
        monkeypatch.setattr(home_api, "brightness", lambda: 0)
        deadline = time.monotonic() + 2
        while len(sent) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.post("/api/home", json={"op": "light", "auto": False}).is_success
        assert sent == ["SET_LED 255 white", "SET_LED 0 off"] * 2


def test_read_only_plan(api):
    client, calls = api
    assert client.get("/api/preview?x=1&y=2").status_code == 401
    pair(client)
    assert client.get("/api/preview?x=1&y=-2").is_success
    assert calls == [("preview", {"p": [1.0, -2.0]})]
    assert client.get("/api/preview?x=1&y=-2&yaw=1.5").is_success
    assert calls[-1] == ("preview", {"p": [1.0, -2.0], "yaw": 1.5})
    assert client.get("/api/preview?x=1&y=2&yaw=nan").status_code == 409
    assert (
        client.post("/api/home", json={"op": "preview", "p": [1, 2]}).status_code == 400
    )


def test_reset_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(home_api, "DATA", tmp_path)
    calls = []
    monkeypatch.setattr(home_api.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    names = ["home.yaml", "floor-19.pgm", "items.json", "dock-marker.json"]
    for name in names + ["events.jsonl", "sounds"]:
        (tmp_path / name).write_text(name)
    home_api.restart_navigation(True)
    assert [cmd[1] for cmd in calls] == ["stop", "start"]
    (archive,) = (tmp_path / "map-archive").iterdir()
    for name in names:
        assert not (tmp_path / name).exists()
        assert (archive / name).read_text() == name
    assert (tmp_path / "sounds").exists() and (tmp_path / "events.jsonl").exists()


def test_reset_guard(api, monkeypatch):
    client, calls = api
    pair(client)
    status = {
        "mode": "idle",
        "speed": [0, 0],
        "cmd": [0, 0],
        "map_session": "old",
        "scan_mismatch": True,
        "mapping": True,
        "map": {"revision": 1},
    }

    def rpc(op):
        if op == "state":
            return status.copy()
        calls.append(op)
        return {}

    monkeypatch.setattr(home_api, "rpc", rpc)
    monkeypatch.setattr(
        home_api, "restart_navigation", lambda reset, key, progress: calls.append(reset)
    )
    data = {"op": "reset", "session": "old", "confirm": True}
    for change in (
        {"mode": "manual"},
        {"speed": [0.05, 0]},
        {"cmd": [0.1, 0]},
        {"updating": True},
    ):
        with monkeypatch.context() as m:
            for k, v in change.items():
                m.setitem(status, k, v)
            assert client.post("/api/home", json=data).status_code == 409
    for change in ({"confirm": False}, {"session": "stale"}):
        assert client.post("/api/home", json={**data, **change}).status_code == 409
    assert calls == []
    assert client.post("/api/home", json=data).json() == {"restarting": True}
    assert client.post("/api/home", json=data).status_code == 409
    assert client.post("/api/home", json={"op": "explore"}).status_code == 409
    pending = client.get("/api/home").json()
    assert pending["restarting"] and pending["operation"] == "reset"
    assert 0 < pending["progress"] < 100 and pending["stage"]
    assert calls == ["stop", True]


def test_release_before_next_nonce(api):
    client, calls = api
    pair(client)
    for speed in [0.11, 0.165, 0.22]:
        with client.websocket_connect("/drive") as ws:
            ws.send_json(dict(ws.receive_json(), held=True, velocity=[speed, 0]))
            ws.send_json({"held": False})
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
        assert calls[-2][1]["velocity"] == [speed, 0]
        assert calls[-1][1]["release"] is True


def test_named_map_library(api, monkeypatch, tmp_path):
    import map_library

    client, calls = api
    assert client.get("/api/maps").status_code == 401
    pair(client)
    state = {
        "mode": "idle",
        "mapping": True,
        "map_session": "draft",
        "speed": [0, 0],
        "cmd": [0, 0],
        "map": {"revision": 1},
    }
    saves = iter(["floor-1797696010430351249", "floor-1797696012430351249"])

    def rpc(op):
        if op == "state":
            return state.copy()
        if op == "save":
            key = next(saves)
            (tmp_path / "home.yaml").write_text(f"image: {key}.pgm\nresolution: 0.04\n")
            (tmp_path / (key + ".pgm")).write_bytes(
                b"P5\n16 16\n255\n" + bytes(range(256))
            )
            state["saved"] = True
        return {}

    monkeypatch.setattr(home_api, "rpc", rpc)

    def action(**body):
        return client.post("/api/home", json=body)

    assert action(op="save", name="   ").status_code == 409
    assert action(op="save", name="Дом", session="stale").status_code == 409
    assert not (tmp_path / "home.yaml").exists()
    first = action(op="save", name="Дом", session="draft").json()
    assert first["name"] == "Дом"
    (tmp_path / "items.json").write_text("[]")
    (tmp_path / "dock-marker.json").write_text('{"point":[0,0]}')
    second = action(op="save", name="Дом").json()
    assert first["id"] != second["id"]
    assert client.get("/api/maps").json() == {
        "current": second["id"],
        "maps": [second, first],
    }
    assert (
        action(op="rename_map", id=first["id"], name="Кухня").json()["name"] == "Кухня"
    )
    assert action(op="rename_map", id="../", name="1").status_code == 409
    assert action(op="rename_map", id=first["id"], name="a" * 81).status_code == 409
    (tmp_path / "items.json").write_text('[{"name":"Новая"}]')
    (tmp_path / "dock-marker.json").unlink()
    load = {"op": "load", "id": first["id"], "session": "draft", "confirm": True}
    for change in ({"id": "../home"}, {"session": "old"}, {"confirm": False}):
        assert action(**{**load, **change}).status_code == 409
    state["speed"] = [0.1, 0]
    assert action(**load).status_code == 409
    state["speed"] = [0, 0]
    monkeypatch.setattr(
        home_api.subprocess, "run", lambda cmd, **kw: calls.append(cmd[1])
    )
    assert action(**load).json() == {"restarting": True}
    deadline = time.monotonic() + 2
    while "start" not in calls and time.monotonic() < deadline:
        time.sleep(0.01)
    assert calls == ["stop", "start"]
    assert map_library.map_id(tmp_path) == first["id"]
    assert (tmp_path / "items.json").read_text() == "[]"
    assert (tmp_path / "dock-marker.json").exists()
    assert map_library.sync(tmp_path)["name"] == "Кухня"
    map_library.activate(tmp_path, second["id"], home_api.archive_map)
    assert "Новая" in (tmp_path / "items.json").read_text()
    assert not (tmp_path / "dock-marker.json").exists()
    home_api.archive_map(tmp_path)
    assert len(map_library.listing(tmp_path)["maps"]) == 2


def test_import_and_preview(api, tmp_path):
    import re
    import shutil

    client, _ = api
    key = "floor-1797696010430351249"
    (tmp_path / "home.yaml").write_text(f"image: {key}.pgm\n")
    (tmp_path / (key + ".pgm")).write_bytes(b"P5\n16 16\n255\n" + bytes(range(256)))
    url = f"/api/maps/{key}/preview.png"
    assert client.get(url).status_code == 401
    pair(client)
    (item,) = client.get("/api/maps").json()["maps"]
    assert re.fullmatch(r"Карта \d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2}", item["name"])
    assert client.get("/api/maps/bad/preview.png").status_code == 404
    if shutil.which("ffmpeg"):
        image = client.get(url)
        assert image.content.startswith(b"\x89PNG")
        assert client.get(url).content == image.content


def test_map_activation_rollback(tmp_path, monkeypatch):
    import map_library

    for number in [1, 2]:
        key = f"floor-{number}"
        (tmp_path / "home.yaml").write_text(f"image: {key}.pgm\n")
        (tmp_path / (key + ".pgm")).write_bytes(b"image")
        (tmp_path / "items.json").write_text(str(number))
        map_library.sync(tmp_path)
    replace = os.replace

    def fail(src, dst):
        if dst == tmp_path / "home.yaml":
            raise OSError("no space")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        map_library.activate(tmp_path, "floor-1", home_api.archive_map)
    assert map_library.map_id(tmp_path) == "floor-2"
    assert (tmp_path / "items.json").read_text() == "2"
    assert (tmp_path / "floor-2.pgm").is_file()


def test_align_is_authenticated_read_only_preview(api):
    client, calls = api
    url = "/api/align?x=0.1&y=-0.2&session=test"
    assert client.get(url).status_code == 401
    pair(client)
    assert client.get(url).is_success
    assert client.get(url + "&yaw=0.4").is_success
    assert client.get(url + "&yaw=bad").status_code == 422
    assert client.post("/api/home", json={"op": "align"}).status_code == 400
    assert calls == [
        ("align", {"session": "test", "p": [0.1, -0.2], "yaw": angle})
        for angle in [None, 0.4]
    ]


def test_restart_reports_map_and_lidar_stages(api, monkeypatch):
    client, _ = api
    pair(client)
    state = {
        "mode": "idle",
        "map_session": "old",
        "speed": [0, 0],
        "cmd": [0, 0],
        "mapping": True,
    }
    monkeypatch.setattr(
        home_api, "rpc", lambda op: state.copy() if op == "state" else {}
    )
    monkeypatch.setattr(home_api.subprocess, "run", lambda *args, **kw: None)

    def wait_for(progress):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            status = client.get("/api/home").json()
            if status.get("progress") == progress:
                return status
            time.sleep(0.04)
        pytest.fail(str(status))

    assert client.post(
        "/api/home", json={"op": "reset", "confirm": True, "session": "old"}
    ).is_success
    assert wait_for(72)["stage"] == "Ожидаю карту"
    state.update(map={"revision": 1}, map_session="new", scan_age=1.5)
    assert wait_for(85)["stage"] == "Ожидаю лидар"
    assert client.post("/api/home", json={"op": "sounds", "on": True}).is_success
    assert client.get("/api/home").json()["sounds"]
    state.update(scan_age=0.05)
    assert wait_for(None)["map_session"] == "new"


def test_costmap_is_private_and_optional(api):
    client, calls = api
    assert client.get("/api/local-costmap").status_code == 401
    pair(client)
    assert client.get("/api/local-costmap").status_code == 503
    assert client.get("/api/home").is_success
    assert calls == [("state", {})]


def test_delete_inactive_snapshot_only(api, tmp_path):
    import map_library

    client, calls = api
    url = "/api/home"
    body = {"op": "delete_map", "id": "floor-1", "confirm": True}
    assert client.post(url, json=body).status_code == 401
    pair(client)
    for key in ("floor-1", "floor-2"):
        (tmp_path / "home.yaml").write_text(f"image: {key}.pgm\n")
        (tmp_path / (key + ".pgm")).write_bytes(b"grid")
        (tmp_path / "items.json").write_text(key)
        map_library.sync(tmp_path)
    for change in ({"confirm": False}, {"id": "../"}, {"id": "floor-2"}):
        assert client.post(url, json={**body, **change}).status_code == 409
    assert client.post(url, json=body).is_success
    assert not (tmp_path / "maps/floor-1").exists()
    assert (tmp_path / "items.json").read_text() == "floor-2"
    assert [m["id"] for m in client.get("/api/maps").json()["maps"]] == ["floor-2"]
    assert client.post(url, json=body).status_code == 409
    assert not any(op == "stop" for op, _ in calls)


@pytest.mark.parametrize("initial", [True, False])
def test_find_robot_restores_lamp_even_when_muted(api, monkeypatch, initial):
    client, calls = api
    monkeypatch.setattr(home_api, "FIND_INTERVAL", 0.001)
    monkeypatch.setattr(home_api, "play", lambda name: calls.append(("play", name)))
    pair(client)
    client.post("/api/home", json={"op": "lamp", "on": initial})
    calls.clear()
    assert client.post("/api/home", json={"op": "find"}).is_success
    on, off = "SET_LED 255 white", "SET_LED 0 off"
    assert [v for op, v in calls if op == "uart"] == (
        [off, on] if initial else [on, off]
    ) * 3
    assert ("play", "find") in calls
    assert client.get("/api/home").json()["light"]["manual"] == initial
    assert client.get("/api/home").json()["light"]["on"] == initial
    assert not client.get("/api/home").json()["sounds"]
    with wave.open(str(home_api.ROOT / "music/find.wav")) as audio:
        assert audio.getnframes() > audio.getframerate()


def test_find_audio_error_still_restores_lamp(api, monkeypatch):
    client, calls = api
    pair(client)
    monkeypatch.setattr(home_api, "FIND_INTERVAL", 0.001)

    def no_audio(_):
        raise OSError()

    monkeypatch.setattr(home_api, "play", no_audio)
    result = client.post("/api/home", json={"op": "find"})
    assert result.status_code == 503 and "звук" in result.json()["detail"]
    assert not client.get("/api/home").json()["light"]["on"]
    assert client.get("/engineering", follow_redirects=False).headers["location"] == "/"


def test_speaker_usb_fallback(monkeypatch, tmp_path):
    import subprocess
    from pathlib import Path

    monkeypatch.delenv("TB_AUDIO_DEVICE", raising=False)
    monkeypatch.setattr(Path, "is_symlink", lambda _: True)
    monkeypatch.setattr(Path, "resolve", lambda _: Path("/dev/snd/controlC5"))
    monkeypatch.setattr(Path, "is_socket", lambda _: True)
    attempts = []

    def play(args, env, **kwargs):
        attempts.append(next(arg for arg in args if arg.startswith("--audio-device")))
        if len(attempts) == 1:
            assert env["PULSE_SERVER"].endswith("/pulse/native")
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "run", play)
    home_api.play("find")
    assert attempts == [
        "--audio-device=pulse/alsa_output.usb-GeneralPlus_USB_Audio_Device-00.analog-stereo",
        "--audio-device=alsa/plughw:5,0",
    ]


def test_history_is_private_and_does_not_send_commands(api):
    client, calls = api
    assert client.get("/api/history").status_code == 401
    pair(client)
    assert (
        client.get("/api/history", headers={"Origin": "http://elsewhere"}).status_code
        == 403
    )
    response = client.get("/api/history")
    assert response.is_success
    assert response.json()["samples"] == []
    assert all(op == "state" for op, _ in calls)
