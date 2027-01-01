"""Authenticated local API. The robot owns missions even when all browsers close."""

import asyncio
import fcntl
import hmac
import json
import math
import os
import secrets
import socket
import sqlite3
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Optional

import map_library
from dock_marker import DockMarker
from fastapi import HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool
from usage_history import UsageHistory, voltage_to_battery_percent
from vision import FRAME_URL, VisionPreview

ROOT = Path(__file__).parent
DATA = Path(os.environ.get("TB_DATA", str(Path.home() / ".local/share/turtlebot")))
CODE = DATA / "pairing-code"
LIGHT_INTERVAL = 3
FIND_INTERVAL = 0.32
QUICK_ACTIONS = (None, "lamp", "find", "stop", "reboot", "shutdown")
QUICK_SLOTS = 8


def normalize_quick_actions(layout):
    # Older Jetson files and first-time imports from cached pages have four slots.
    if (
        isinstance(layout, list)
        and len(layout) in (4, QUICK_SLOTS)
        and all(item in QUICK_ACTIONS for item in layout)
    ):
        return layout + [None] * (QUICK_SLOTS - len(layout))
    return None


def read_quick_actions():
    # Only a missing file permits a browser to import its former local layout.
    try:
        layout = normalize_quick_actions(
            json.loads((DATA / "quick-actions.json").read_text())
        )
        if layout is not None:
            return layout
    except FileNotFoundError:
        return None
    except ValueError:
        pass
    return [None] * QUICK_SLOTS


# The same rounded charge as the header. Require consecutive fresh samples.
LOW_PERCENT = 5
LOW_CONFIRM = 3.0
SHUTDOWN_DELAY = 60.0
ALARM_SOUND_INTERVAL = 5.0
MONITOR_INTERVAL = 0.5
ALARM_RED = "SET_LED 40 red"


class BatteryShutdown:
    """One countdown per discharge, owned by the Jetson, not a browser."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.skipped = self.committed = False
        self.last = self.low_since = self.alert = None

    def reset(self):
        self.last = self.low_since = self.alert = None

    def state(self):
        alert = self.alert
        return {
            "auto_shutdown": self.enabled,
            "shutdown_id": alert[0] if alert else None,
            "shutdown_in": max(0, math.ceil(alert[1] - time.monotonic()))
            if alert
            else None,
        }

    def observe(self, now, status, raw_voltage):
        # The ROS state can retain the last good voltage when INA226 goes offline.
        # Also require a fresh numeric PWR sample from the independent raw reader.
        v = status.get("voltage")
        age = status.get("odom_age")
        if (
            not self.enabled
            or self.committed
            or status.get("updating")
            or status.get("fw") is not True
            or type(age) not in (int, float)
            or not 0 <= age <= 0.35
            or type(v) not in (int, float)
            or not 11 <= v <= 17
            or type(raw_voltage) not in (int, float)
            or not 11 <= raw_voltage <= 17
        ):
            self.reset()
            return False
        if status.get("charging_likely"):
            self.skipped = False
            self.reset()
            return False
        pct = voltage_to_battery_percent(v)
        raw_pct = voltage_to_battery_percent(raw_voltage)
        # A rebound of just one percent must not undo a one-time cancellation.
        if min(pct, raw_pct) >= 8:
            self.skipped = False
        if self.skipped or max(pct, raw_pct) > LOW_PERCENT:
            self.reset()
            return False
        if self.last is None or not 0 <= now - self.last <= 2:
            self.reset()
            self.low_since = now
        self.last = now
        if not self.alert and now - self.low_since >= LOW_CONFIRM:
            self.alert = (secrets.token_hex(8), now + SHUTDOWN_DELAY)
        return bool(self.alert and now >= self.alert[1])


def rpc(op, **args):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.settimeout({"align": 4.5, "preview": 2.5}.get(op, 1.3))
        sock.bind("")
        sock.connect(str(DATA / "home.sock"))
        sock.send(
            json.dumps(
                dict(args, op=op, time=time.monotonic()), allow_nan=False
            ).encode()
        )
        reply = sock.recv(220000)
    if op == "png":
        return reply
    result = json.loads(reply)
    if "error" in result:
        raise ValueError(result["error"])
    return result


def brightness():
    with urllib.request.urlopen(FRAME_URL, timeout=4) as frame:
        data = frame.read(2000000)
    gray = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-vf",
            "scale=32:24",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ],
        input=data,
        stdout=subprocess.PIPE,
        timeout=3,
        check=True,
    ).stdout
    if len(gray) != 768:
        raise ValueError("Кадр недоступен")
    return round(sum(gray) / len(gray))


SOUNDS = {
    "Поездка начата": "start",
    "Исследование начато": "start",
    "На месте": "arrive",
    "Карта сохранена": "saved",
    "Доступные границы исследованы": "saved",
    "Препятствие": "attention",
    "Запретная зона": "attention",
    "Маршрут недоступен": "attention",
    "Нет продвижения. Проверьте колёса и ковёр": "attention",
    "Низкое напряжение батареи": "battery",
    "Возврат к доку": "battery",
    "У дока. Подключите зарядку": "arrive",
}


def speaker_outputs():
    # The system service has no login environment. Avoid spawning a second
    # PulseAudio server or routing cues to Jetson's internal audio/HDMI.
    if os.getenv("TB_AUDIO_DEVICE"):
        yield os.environ["TB_AUDIO_DEVICE"], {}
        return
    card = Path("/dev/snd/by-id/usb-GeneralPlus_USB_Audio_Device-00")
    if not card.is_symlink():
        yield "alsa/default", {}
        return
    pulse = Path("/run/user") / str(os.getuid()) / "pulse/native"
    if pulse.is_socket():
        yield (
            "pulse/alsa_output.usb-GeneralPlus_USB_Audio_Device-00.analog-stereo",
            {"PULSE_SERVER": "unix:" + str(pulse)},
        )
    # The USB card number can change when the webcam reconnects.
    control = card.resolve().name
    if not control.startswith("controlC") or not control[8:].isdigit():
        raise OSError("USB speaker unavailable")
    yield "alsa/plughw:" + control[8:] + ",0", {}


def play(name):
    for output, extra in speaker_outputs():
        try:
            subprocess.run(
                [
                    "mpv",
                    "--no-config",
                    "--no-video",
                    "--msg-level=all=error",
                    "--volume=65",
                    "--audio-device=" + output,
                    str(ROOT / "music" / (name + ".wav")),
                ],
                env={**os.environ, **extra},
                timeout=4,
                check=True,
            )
            return
        except subprocess.CalledProcessError:
            print(f"Audio output unavailable: {output}", flush=True)
    raise OSError("Нет доступного аудиовыхода")


async def event_audio():
    # Keep audio independent of browser sessions. Never replay old events on boot.
    log = DATA / "events.jsonl"
    offset = log.stat().st_size if log.exists() else 0
    while True:
        await asyncio.sleep(0.35)
        try:
            with log.open("rb") as stream:
                if stream.seek(0, 2) < offset:
                    offset = 0
                stream.seek(offset)
                lines = stream.readlines()
                offset = stream.tell()
            if lines and (DATA / "sounds").exists():
                for line in reversed(lines):
                    name = SOUNDS.get(json.loads(line)["text"])
                    if name:
                        await run_in_threadpool(play, name)
                        break
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            continue


def archive_map(directory):
    """Keep the saved map and its coordinates together, outside the active set."""
    archive = directory / "map-archive" / str(time.time_ns())
    archive.mkdir(parents=True, mode=0o700)
    moved = []
    try:
        for name in ("items.json", "dock-marker.json", "home.yaml"):
            path = directory / name
            if path.exists():
                path.rename(archive / name)
                moved.append(path)
        # Our map server writes unique floor-*.pgm files alongside home.yaml.
        for path in directory.glob("floor-*.pgm"):
            path.rename(archive / path.name)
            moved.append(path)
    except OSError:
        for path in reversed(moved):
            (archive / path.name).rename(path)
        raise
    return archive


def restart_navigation(reset, key=None, progress=lambda value, text: None):
    def docker(*args):
        subprocess.run(
            ["docker", *args, "ros2_humble_tx2"],
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=30,
        )

    with (DATA / "mcu.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if reset or key:
            docker("stop", "-t", "5")
            try:
                progress(25, "Открываю карту" if key else "Создаю черновик")
                if key:
                    map_library.activate(DATA, key, archive_map)
                else:
                    with map_library.lock:
                        archive_map(DATA)
            finally:
                progress(40, "Запускаю навигацию")
                docker("start")
        else:
            docker("restart", "-t", "5")


def install(app, send, *, battery_voltage=None, poweroff=None):
    DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not CODE.exists():
        with open(os.open(CODE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(f"{secrets.randbelow(100000000):08d}\n")
    code = CODE.read_text().strip()
    if not code:
        raise RuntimeError("Empty pairing code")
    secret = DATA / "browser.key"
    if not secret.exists():
        with open(
            os.open(secret, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
        ) as f:
            f.write(secrets.token_hex(32))
    session = hmac.digest(secret.read_bytes(), code.encode(), "sha256").hex()
    failures = []
    disabled_path = DATA / "auto-shutdown-disabled"
    battery = BatteryShutdown(not disabled_path.exists())
    warning = None
    light_path = DATA / "automatic-light"
    light = {"auto": light_path.exists(), "on": False, "manual": False, "level": None}
    light_lock = asyncio.Lock()
    votes = 0

    async def set_lamp(on):
        # Serialize camera and button commands independently of drive control.
        cmd = "SET_LED 255 white" if on else "SET_LED 0 off"
        if not await run_in_threadpool(send, cmd):
            return False
        light["on"] = on
        return True

    async def find_robot():
        if restarting or battery.alert or light_lock.locked():
            raise HTTPException(409, "Подсветка пока занята")

        async def blink():
            previous = light["on"]
            try:
                for i in range(5):
                    if not await set_lamp(not previous if i % 2 == 0 else previous):
                        return False
                    await asyncio.sleep(FIND_INTERVAL)
            finally:
                restored = await set_lamp(previous)
            return restored

        # Explicit locate requests work even when automatic event sounds are muted.
        async with light_lock:
            flashed, audio = await asyncio.gather(
                blink(), run_in_threadpool(play, "find"), return_exceptions=True
            )
        failures = []
        if flashed is not True:
            failures.append("подсветку")
        if isinstance(audio, BaseException):
            failures.append("звук")
        if failures:
            raise HTTPException(503, "Не удалось включить " + " и ".join(failures))
        return {"ok": True}

    owner = None
    last_manual = 0.0
    epoch = 0
    lock = asyncio.Lock()
    marker = DockMarker(DATA)
    restarting = False
    restart_info = {}
    legacy_session = secrets.token_hex(
        8
    )  # Until the first restart of an older ROS node.

    async def restart(reset, key=None):
        nonlocal restarting

        def progress(value, text):
            nonlocal restart_info
            restart_info = dict(restart_info, progress=value, stage=text)

        try:
            await run_in_threadpool(restart_navigation, reset, key, progress)
            progress(55, "Ожидаю данные навигации")
            for _ in range(90):
                await asyncio.sleep(1)
                try:
                    status = await run_in_threadpool(rpc, "state")
                    if not status.get("map"):
                        progress(72, "Ожидаю карту")
                    elif status.get("scan_age") is None or status["scan_age"] > 0.45:
                        progress(85, "Ожидаю лидар")
                    else:
                        return
                except (ValueError, OSError):
                    continue
            raise RuntimeError("ROS did not publish a map and fresh scan")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"Navigation restart failed: {exc}", flush=True)
            app.state.restart_error = (
                "Не удалось перезапустить навигацию. Проверьте ROS"
            )
        finally:
            restarting = False

    async def warn_battery(alert):
        # Wall-clock changes and browser traffic must not affect the alarm cadence.
        start = alert[1] - SHUTDOWN_DELAY

        async def tones():
            when = start
            while battery.alert == alert and when < alert[1]:
                await asyncio.sleep(max(0, when - time.monotonic()))
                if battery.alert != alert or time.monotonic() >= alert[1]:
                    return
                try:
                    await run_in_threadpool(play, "battery")
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"Battery sound unavailable: {exc}", flush=True)
                when += ALARM_SOUND_INTERVAL

        async def flash(command):
            try:
                await run_in_threadpool(send, command)
            except OSError as exc:
                print(f"Battery light unavailable: {exc}", flush=True)

        audio = asyncio.create_task(tones())
        try:
            async with light_lock:
                try:
                    while battery.alert == alert and time.monotonic() < alert[1]:
                        await flash(ALARM_RED)
                        await asyncio.sleep(0.25)
                        await flash("SET_LED 0 off")
                        await asyncio.sleep(0.75)
                finally:
                    restore = light["on"] and not battery.committed
                    await flash("SET_LED 255 white" if restore else "SET_LED 0 off")
        finally:
            audio.cancel()
            await asyncio.gather(audio, return_exceptions=True)

    def sync_alarm():
        nonlocal warning
        if warning and warning[0] != battery.alert:
            warning[1].cancel()
            warning = None
        if battery.alert and not warning:
            warning = battery.alert, asyncio.create_task(warn_battery(battery.alert))

    async def check_battery(status):
        nonlocal epoch, owner
        if not battery.observe(time.monotonic(), status, battery_voltage()):
            sync_alarm()
            return
        alert = battery.alert
        async with lock:
            if restarting or battery.alert != alert:
                return
            try:
                # The HTTP middleware is not involved in an unattended shutdown.
                with (DATA / "mcu.lock").open("a") as guard:
                    fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    epoch += 1
                    owner = None
                    await run_in_threadpool(rpc, "stop")
                    final = await run_in_threadpool(rpc, "state")
                    if battery.alert != alert or not battery.observe(
                        time.monotonic(), final, battery_voltage()
                    ):
                        return
                    battery.committed = True
                    battery.reset()
                    sync_alarm()
                    # SHUTDOWN latches ESP32 motor disable until reboot. Only send
                    # it after Linux has accepted the poweroff request.
                    if await run_in_threadpool(poweroff):
                        try:
                            await run_in_threadpool(send, "SHUTDOWN")
                        except OSError as exc:
                            print(
                                f"ESP32 unavailable after poweroff: {exc}", flush=True
                            )
                    else:
                        battery.committed = False
                        print(
                            "Low battery poweroff failed, restarting countdown",
                            flush=True,
                        )
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                battery.committed = False
                print(f"Low battery poweroff deferred: {exc}", flush=True)
            finally:
                battery.reset()
                sync_alarm()

    history = UsageHistory(
        DATA, Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    )

    def uptime():
        return time.clock_gettime(time.CLOCK_BOOTTIME)

    async def record_history():
        # Keep SQLite writes and storage failures out of the shutdown monitor.
        while True:
            reading = await app.state.readings.get()
            try:
                await run_in_threadpool(history.observe, *reading)
            except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
                print(f"Usage history unavailable: {exc}", flush=True)
                await asyncio.sleep(30)

    @app.get("/api/history")
    def usage():
        try:
            return history.snapshot(
                time.time(),
                uptime(),
                LOW_PERCENT if battery.enabled and not battery.skipped else 0,
            )
        except (OSError, sqlite3.Error) as exc:
            raise HTTPException(503, "История временно недоступна") from exc

    async def track_dock():
        # Keep the landmark up to date even with no open browser.
        while True:
            await asyncio.sleep(MONITOR_INTERVAL)
            try:
                status = None if restarting else await run_in_threadpool(rpc, "state")
            except (OSError, ValueError):
                status = None
            readings = app.state.readings
            if readings.full():
                readings.get_nowait()
            readings.put_nowait((None if restarting else status, time.time(), uptime()))
            if restarting or status is None:
                battery.reset()
                sync_alarm()
                continue
            if poweroff is not None and battery_voltage is not None:
                await check_battery(status)
            try:
                await run_in_threadpool(marker.update, status, time.monotonic())
                if status.get("saved") and not restarting:
                    await run_in_threadpool(map_library.sync, DATA)
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def authenticated(req):
        return hmac.compare_digest(req.cookies.get("tb", "").encode(), session.encode())

    def same_site(req):
        origin = req.headers.get("origin")
        return origin is None or origin in (
            "http://" + req.headers["host"],
            "https://" + req.headers["host"],
        )

    @app.middleware("http")
    async def protect(req: Request, call_next):
        if not same_site(req):
            return Response(status_code=403)
        if req.url.path not in ("/", "/api/pair") and not authenticated(req):
            return Response(status_code=401)
        if req.url.path.rstrip("/") in ("/api/shutdown", "/api/reboot"):
            with (DATA / "mcu.lock").open("a") as guard:
                try:
                    fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return Response("Идёт обновление ESP32", status_code=409)
                result = await call_next(req)
        else:
            result = await call_next(req)
        result.headers["Cache-Control"] = "no-store"
        result.headers["X-Frame-Options"] = "DENY"
        return result

    @app.post("/api/pair")
    def pair(body: dict, response: Response):
        now = time.monotonic()
        failures[:] = [t for t in failures if t > now - 60]
        if len(failures) >= 8:
            raise HTTPException(429, "Попробуйте через минуту")
        if not hmac.compare_digest(str(body.get("code", "")).encode(), code.encode()):
            failures.append(now)
            raise HTTPException(403, "Проверьте код подключения")
        response.set_cookie(
            "tb", session, httponly=True, samesite="strict", max_age=2592000
        )
        return {"ok": True}

    @app.get("/engineering")
    def engineering():
        return RedirectResponse("/")

    @app.post("/api/quick-actions")
    def update_quick_actions(body: dict):
        initial = (
            normalize_quick_actions(body["initial"])
            if set(body) == {"initial"}
            else None
        )
        slot = body.get("slot")
        if not (
            initial is not None
            or (
                set(body) == {"slot", "action"}
                and type(slot) is int
                and 0 <= slot < QUICK_SLOTS
                and body["action"] in QUICK_ACTIONS
            )
        ):
            raise HTTPException(400, "Проверьте номер кнопки и действие")
        try:
            # Merge edits under one lock. Readers only see complete layouts.
            with (DATA / "quick-actions.lock").open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                current = read_quick_actions()
                if initial is not None:
                    if current is not None:
                        return {"quick_actions": current}
                    layout = initial
                else:
                    layout = current or [None] * QUICK_SLOTS
                    layout[slot] = body["action"]
                tmp = DATA / "quick-actions.tmp"
                tmp.write_text(json.dumps(layout))
                tmp.replace(DATA / "quick-actions.json")
                return {"quick_actions": layout}
        except OSError:
            raise HTTPException(503, "Не удалось сохранить кнопки на роботе")

    @app.get("/api/home")
    def state():
        try:
            quick_actions = read_quick_actions()
        except OSError:
            # A damaged settings directory must not break telemetry or controls.
            quick_actions = [None] * QUICK_SLOTS
        if restarting:
            return dict(
                restart_info,
                restarting=True,
                quick_actions=quick_actions,
                light=light,
                sounds=(DATA / "sounds").exists(),
                **battery.state(),
            )
        try:
            data = rpc("state")
            data.setdefault("map_session", legacy_session)
            data["restart_error"] = getattr(app.state, "restart_error", None)
            data["dock_marker"] = marker.visible(data)
            if data.get("saved"):
                try:
                    key = map_library.map_id(DATA)
                    data["saved_map"] = map_library.entry(DATA, key)
                except (ValueError, OSError):
                    data["saved_map"] = None
            data["battery_percent"] = voltage_to_battery_percent(data.get("voltage"))
            return dict(
                data,
                quick_actions=quick_actions,
                light=light,
                sounds=(DATA / "sounds").exists(),
                **battery.state(),
            )
        except (OSError, ValueError):
            raise HTTPException(
                503, getattr(app.state, "restart_error", None) or "Ожидание ROS"
            )

    @app.get("/api/maps")
    def maps():
        if restarting:
            raise HTTPException(409, "Навигация перезапускается")
        try:
            return map_library.listing(DATA)
        except (ValueError, OSError):
            raise HTTPException(503, "Не удалось открыть список карт")

    @app.get("/api/maps/{key}/preview.png")
    def map_preview(key: str):
        try:
            return FileResponse(
                map_library.thumbnail(DATA, key), media_type="image/png"
            )
        except (ValueError, OSError, subprocess.SubprocessError):
            raise HTTPException(404, "Миниатюра недоступна")

    @app.get("/api/align")
    def align(x: float, y: float, session: str, yaw: Optional[float] = None):  # noqa: UP045 - Jetson runs Python 3.8
        # Read-only. Only a separate, explicit "initial" action can set a pose.
        if restarting:
            raise HTTPException(409, "Навигация перезапускается")
        try:
            return rpc("align", p=[x, y], yaw=yaw, session=session)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        except OSError:
            raise HTTPException(503, "Поиск позиции не ответил")

    @app.get("/api/preview")
    def preview(x: float, y: float, yaw: Optional[float] = None):
        # Never take the motion lock while waiting for a read-only planner result.
        if restarting:
            raise HTTPException(409, "Навигация перезапускается")
        try:
            if yaw is not None:
                if not math.isfinite(yaw):
                    raise ValueError("Проверьте направление")
                return rpc("preview", p=[x, y], yaw=yaw)
            return rpc("preview", p=[x, y])
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        except OSError:
            raise HTTPException(503, "Планировщик не отвечает")

    vision = VisionPreview(ROOT / "vision_assets")

    @app.get("/api/vision")
    async def vision_preview(source: str = "camera", sample: int = 0):
        if source not in ("camera", "simulation") or not 0 <= sample < 3:
            raise HTTPException(422, "Неизвестный источник изображения или номер кадра")
        return await vision.preview(source, sample)

    @app.get("/api/local-costmap")
    def local_costmap():
        if restarting:
            raise HTTPException(503, "Навигация перезапускается")
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                sock.settimeout(1.1)
                sock.bind("")
                sock.connect(str(DATA / "costmap.sock"))
                sock.send(b"costmap")
                data = sock.recv(100000)
            if data:
                return Response(data, media_type="application/json")
        except OSError:
            pass
        raise HTTPException(503, "Нет данных локальной карты Nav2")

    @app.get("/api/map.png")
    def image():
        try:
            return Response(rpc("png"), media_type="image/png")
        except OSError:
            raise HTTPException(503, "Карта недоступна")

    @app.post("/api/home")
    async def action(body: dict):
        nonlocal owner, epoch, votes, restarting, restart_info
        op = body.pop("op", None)
        if op == "find":
            return await find_robot()
        if op == "cancel_shutdown":
            if not battery.alert or battery.alert[0] != body.get("id"):
                raise HTTPException(409, "Этот отсчёт уже завершён")
            battery.skipped = True
            battery.reset()
            sync_alarm()
            return {"ok": True}
        if op in ("sounds", "auto_shutdown"):
            on = body.get("on")
            if not isinstance(on, bool):
                raise HTTPException(400, "Укажите состояние переключателя")
            # For auto shutdown the marker opts out, so a new robot is protected.
            path, present = (
                (disabled_path, not on)
                if op == "auto_shutdown"
                else (DATA / "sounds", on)
            )
            try:
                if present:
                    path.touch()
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                raise HTTPException(503, "Не удалось сохранить настройку")
            if op == "auto_shutdown" and on != battery.enabled:
                battery.enabled = on
                battery.skipped = False
                battery.reset()
                sync_alarm()
            return {"on": on}
        if op in ("lamp", "light"):
            if battery.alert:
                raise HTTPException(409, "Подсветка предупреждает о низком заряде")
            enabled = body.get("on" if op == "lamp" else "auto")
            if not isinstance(enabled, bool):
                raise HTTPException(400, "Укажите состояние света")
            async with light_lock:
                if op == "lamp":
                    if not await set_lamp(enabled):
                        raise HTTPException(503, "Не удалось переключить свет")
                    light["manual"] = enabled
                else:
                    if enabled:
                        light_path.touch()
                    else:
                        if (
                            light["on"]
                            and not light["manual"]
                            and not await set_lamp(False)
                        ):
                            raise HTTPException(503, "Не удалось выключить свет")
                        light_path.unlink(missing_ok=True)
                    light["auto"] = enabled
                votes = 0
                light["level"] = None
                return light.copy()
        if op not in (
            "go",
            "initial",
            "stop",
            "save",
            "explore",
            "edit",
            "rooms",
            "destination",
            "reserve",
            "load",
            "reset",
            "rename_map",
            "delete_map",
        ):
            raise HTTPException(400, "Неизвестная команда")
        async with lock:
            if battery.committed and op != "stop":
                raise HTTPException(409, "Jetson выключается")
            if restarting and op != "stop":
                raise HTTPException(409, "Навигация перезапускается")
            if op == "stop":
                epoch += 1
                owner = None
            try:
                if op == "delete_map":
                    if body.get("confirm") is not True:
                        raise ValueError("Подтвердите удаление карты")
                    try:
                        await run_in_threadpool(
                            map_library.delete, DATA, body.get("id")
                        )
                    except OSError:
                        raise HTTPException(503, "Не удалось удалить карту")
                    return {"ok": True}
                if op == "rename_map":
                    return await run_in_threadpool(
                        map_library.rename, DATA, body.get("id"), body.get("name")
                    )
                if op == "save":
                    name = (
                        map_library.checked_name(body["name"])
                        if "name" in body
                        else None
                    )
                    status = await run_in_threadpool(rpc, "state")
                    if "session" in body and body["session"] != status.get(
                        "map_session", legacy_session
                    ):
                        raise ValueError("Карта изменилась. Откройте сохранение заново")
                    await run_in_threadpool(map_library.sync, DATA)
                    await run_in_threadpool(rpc, "save")
                    return await run_in_threadpool(map_library.sync, DATA, name)
                if op in ("load", "reset"):
                    status = await run_in_threadpool(rpc, "state")
                    if status.get("updating"):
                        raise ValueError("Идёт обновление ESP32")
                    if (
                        status["mode"] != "idle"
                        or status["speed"] != [0, 0]
                        or status["cmd"] != [0, 0]
                    ):
                        raise ValueError("Сначала остановите робота")
                    key = None
                    if op == "reset":
                        if body.get("confirm") is not True or body.get(
                            "session"
                        ) != status.get("map_session", legacy_session):
                            raise ValueError("Подтвердите сброс текущей карты")
                    elif "id" in body:
                        if body.get("confirm") is not True or body.get(
                            "session"
                        ) != status.get("map_session", legacy_session):
                            raise ValueError("Подтвердите загрузку карты")
                        key = body["id"]
                        await run_in_threadpool(map_library.entry, DATA, key)
                        if not status["mapping"] and key == map_library.map_id(DATA):
                            raise ValueError("Эта карта уже загружена")
                    elif not (status["mapping"] and status["saved"]):
                        raise ValueError("Сначала сохраните карту")
                    await run_in_threadpool(map_library.sync, DATA)
                    epoch += 1
                    owner = None
                    await run_in_threadpool(rpc, "stop")
                    restart_info = {
                        "operation": op,
                        "map_id": key,
                        "progress": 10,
                        "stage": "Останавливаю навигацию",
                    }
                    restarting = True
                    app.state.restart_error = None
                    app.state.restart_task = asyncio.create_task(
                        restart(op == "reset", key)
                    )
                    return {"restarting": True}
                return await run_in_threadpool(rpc, op, **body)
            except (TypeError, ValueError) as exc:
                raise HTTPException(409, str(exc))
            except OSError:
                raise HTTPException(503, "Нет связи с ROS")

    @app.websocket("/drive")
    async def drive(ws: WebSocket):
        nonlocal owner, last_manual
        if not authenticated(ws) or not same_site(ws):
            await ws.close(code=1008)
            return
        session_id = None
        connected = epoch
        await ws.accept()
        try:
            while True:
                # A round trip per sample limits queued commands on poor Wi-Fi.
                nonce = secrets.token_hex(6)
                sent = time.monotonic()
                await ws.send_json({"nonce": nonce})
                obj = await ws.receive_json()
                async with lock:
                    now = time.monotonic()
                    if (
                        restarting
                        or battery.committed
                        or connected != epoch
                        or obj.get("nonce") != nonce
                        or now - sent > 0.25
                    ):
                        break
                    if owner not in (None, ws) and now - last_manual < 0.32:
                        break
                    if not obj.get("held"):
                        break
                    result = await run_in_threadpool(
                        rpc, "manual", velocity=obj["velocity"], session=session_id
                    )
                    session_id = result["session"]
                    owner = ws
                    last_manual = now
                # A key-up can arrive before the next nonce. Release ownership
                # immediately so a rapid second press can open its own stream.
                try:
                    await asyncio.wait_for(ws.receive_json(), timeout=0.065)
                except asyncio.TimeoutError:  # noqa: UP041 - Jetson runs Python 3.8
                    continue
                break
        except (WebSocketDisconnect, ValueError, KeyError, OSError, TypeError):
            pass
        finally:
            async with lock:
                if owner is ws:
                    owner = None
                    try:
                        await run_in_threadpool(
                            rpc,
                            "manual",
                            velocity=[0, 0],
                            release=True,
                            session=session_id,
                        )
                    except (OSError, ValueError):
                        pass
            try:
                await ws.close()
            except RuntimeError:
                pass

    async def auto_light():
        nonlocal votes
        while True:
            await asyncio.sleep(LIGHT_INTERVAL)
            if battery.alert or not light["auto"] or light["manual"]:
                continue
            try:
                level = await run_in_threadpool(brightness)
            except (ValueError, OSError, subprocess.SubprocessError):
                light["level"] = None
                votes = 0
                continue
            async with light_lock:
                if not light["auto"] or light["manual"]:
                    continue
                light["level"] = level
                change = level > 128 if light["on"] else level < 44
                votes = votes + 1 if change else 0
                if votes >= 3:
                    await set_lamp(not light["on"])
                    votes = 0

    @app.on_event("startup")
    async def start_light():
        # Python 3.8 queues bind to the loop in which they are created.
        app.state.readings = asyncio.Queue(maxsize=1)
        app.state.history_worker = asyncio.create_task(record_history())
        app.state.dock_worker = asyncio.create_task(track_dock())
        app.state.audio_worker = asyncio.create_task(event_audio())
        app.state.light_worker = asyncio.create_task(auto_light())

    @app.on_event("shutdown")
    async def stop_light():
        app.state.dock_worker.cancel()
        app.state.history_worker.cancel()
        app.state.audio_worker.cancel()
        app.state.light_worker.cancel()
        if warning:
            warning[1].cancel()
            await asyncio.gather(warning[1], return_exceptions=True)

        try:
            await run_in_threadpool(history.flush)
        except (OSError, sqlite3.Error) as exc:
            print(f"Usage history flush failed: {exc}", flush=True)

    return lambda ws: authenticated(ws) and same_site(ws)
