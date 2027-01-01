"""Jetson boot totals and a rolling week of battery observations."""

import math
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

BATTERY_EMPTY_V = 13.2  # 4S Li-Ion/LiPo, приблизительная оценка
BATTERY_FULL_V = 16.8
WEEK = 7 * 86400
MAX_GAP = 150


def voltage_to_battery_percent(voltage):
    if type(voltage) not in (int, float) or not math.isfinite(voltage):
        return None
    pct = (voltage - BATTERY_EMPTY_V) / (BATTERY_FULL_V - BATTERY_EMPTY_V) * 100
    return round(max(0, min(100, pct)))


def estimate_runtime(samples, breaks):
    """Pool substantial, uninterrupted discharge runs, weighted by charge used."""
    seconds = points = 0
    start = end = None
    low = 100
    for i, sample in enumerate(samples + [None]):
        if start is not None and (
            sample is None or sample[3] or i in breaks or sample[1] > low + 3
        ):
            duration = end[0] - start[0]
            drop = start[1] - end[1]
            if duration >= 15 * 60 and drop >= 10:
                seconds += duration
                points += drop
            start = None
        if sample is not None and not sample[3]:
            if start is None:
                start = sample
                low = sample[1]
            low = min(low, sample[1])
            end = sample
    return round(100 * seconds / points) if points else None


def fresh(state):
    age = state.get("odom_age")
    return (
        state.get("fw") is True
        and not state.get("updating")
        and type(age) in (int, float)
        and 0 <= age <= 0.35
    )


def odometry(state, uptime):
    # Local odometry stays in metres even when SLAM relocates the map pose.
    if state.get("odom_source") == "slip":
        return None
    try:
        x, y = state["odom"][:2]
        moving = any(
            abs(state[k][0]) >= 0.005 for k in ("speed", "cmd") if state.get(k)
        )
        if math.isfinite(x) and math.isfinite(y):
            return uptime, state.get("map_session"), x, y, moving
    except (KeyError, TypeError, IndexError, ValueError):
        pass
    return None


class UsageHistory:
    def __init__(self, directory: Path, boot_id: str):
        self.path = directory / "usage.sqlite3"
        self.boot = boot_id
        self.lock = threading.RLock()
        self.previous = self.last_write = self.last_sample = self.uptime = None
        self.pending_m = 0.0
        self.sample = None
        self.ready = False

    def _connect(self):
        db = sqlite3.connect(str(self.path), timeout=0.25)
        if not self.ready:
            try:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS sessions (
                      boot TEXT PRIMARY KEY, started REAL, first_seen REAL,
                      uptime REAL, distance REAL DEFAULT 0);
                    CREATE TABLE IF NOT EXISTS samples (
                      boot TEXT, elapsed REAL, percent INTEGER, voltage REAL,
                      charging INTEGER, PRIMARY KEY (boot,elapsed));
                """)
                self.last_sample = db.execute(
                    "SELECT elapsed, charging FROM samples WHERE boot=? ORDER BY elapsed DESC LIMIT 1",
                    (self.boot,),
                ).fetchone()
                self.ready = True
            except Exception:
                db.close()
                raise
        return db

    def observe(self, status, now, uptime):
        state = status if status and fresh(status) else {}
        with self.lock:
            self.uptime = uptime
            self.started = now - uptime
            prev = self.previous
            curr = self.previous = odometry(state, uptime)
            if prev and curr and prev[1] == curr[1] and (prev[4] or curr[4]):
                dt = uptime - prev[0]
                distance = math.hypot(curr[2] - prev[2], curr[3] - prev[3])
                if 0 < dt <= 2 and distance <= 0.55 * dt + 0.03:
                    self.pending_m += distance

            voltage = state.get("voltage")
            pct = voltage_to_battery_percent(voltage)
            charging = state.get("charging_likely") is True
            if (
                pct is not None
                and 11 <= voltage <= 17
                and state.get("manual_fault") != "Нет данных питания"
            ):
                self.sample = (uptime, pct, voltage, charging)
            else:
                self.sample = None

            stopped = self.pending_m and (not curr or not curr[4])
            if (
                self.last_write is None
                or uptime - self.last_write >= 60
                or stopped
                or self._sample_due()
            ):
                self.flush()

    def _sample_due(self):
        return self.sample and (
            not self.last_sample
            or self.sample[0] - self.last_sample[0] >= 60
            or self.sample[3] != self.last_sample[1]
        )

    def flush(self):
        with self.lock:
            if self.uptime is None:
                return
            with closing(self._connect()) as db, db:
                # A web reload and a robot reboot are different events. Keep one
                # row per Linux boot, correcting its wall clock after NTP sync.
                db.execute(
                    "INSERT OR IGNORE INTO sessions(boot,started,first_seen,uptime) VALUES (?,?,?,?)",
                    (self.boot, self.started, self.uptime, self.uptime),
                )
                db.execute(
                    "UPDATE sessions SET started=?, uptime=max(uptime,?), distance=distance+? WHERE boot=?",
                    (self.started, self.uptime, self.pending_m, self.boot),
                )
                save = self._sample_due()
                if save:
                    db.execute(
                        "INSERT OR REPLACE INTO samples VALUES(?,?,?,?,?)",
                        (self.boot, *self.sample),
                    )
                if self.last_write is None or int(self.last_write // 3600) != int(
                    self.uptime // 3600
                ):
                    db.execute(
                        """DELETE FROM samples WHERE rowid IN (
                        SELECT samples.rowid FROM samples JOIN sessions USING(boot)
                        WHERE started+elapsed < ?)""",
                        (self.started + self.uptime - WEEK,),
                    )
            if save:
                self.last_sample = self.sample[0], self.sample[3]
            self.last_write = self.uptime
            self.pending_m = 0.0

    def snapshot(self, now, uptime, target_percent=0):
        with self.lock, closing(self._connect()) as db:
            total, distance = db.execute(
                "SELECT coalesce(sum(uptime),0),coalesce(sum(distance),0) FROM sessions"
            ).fetchone()
            first = db.execute(
                "SELECT started+first_seen FROM sessions ORDER BY rowid LIMIT 1"
            ).fetchone()
            sessions = []
            for boot, started, duration, metres in db.execute(
                "SELECT boot,started,uptime,distance FROM sessions ORDER BY rowid DESC LIMIT 30"
            ):
                if boot == self.boot:
                    total += max(0, uptime - duration)
                    duration = max(uptime, duration)
                    metres += self.pending_m
                    distance += self.pending_m
                sessions.append(
                    {"started_at": started, "uptime_s": duration, "distance_m": metres}
                )
            rows = db.execute(
                """SELECT boot,started+elapsed,percent,voltage,charging
                FROM samples JOIN sessions USING(boot) WHERE started+elapsed BETWEEN ? AND ?
                ORDER BY started+elapsed""",
                (now - WEEK, now),
            ).fetchall()
            current = (
                self.sample
                if self.sample and 0 <= uptime - self.sample[0] <= 3
                else None
            )
        samples = []
        breaks = set()
        for i, (boot, timestamp, pct, voltage, charging) in enumerate(rows):
            if i and (boot != rows[i - 1][0] or timestamp - samples[-1][0] > MAX_GAP):
                breaks.add(i)
            samples.append([timestamp, pct, voltage, bool(charging)])
        full = estimate_runtime(samples, breaks)
        remaining = (
            round(full * max(0, current[1] - target_percent) / 100)
            if full and current and not current[3]
            else None
        )
        return {
            "now": now,
            "since": first[0] if first else None,
            "total_uptime_s": total,
            "distance_m": distance,
            "sessions": sessions,
            "current": list(current[1:]) if current else None,
            "samples": samples,
            "breaks": sorted(breaks),
            "full_runtime_s": full,
            "remaining_s": remaining,
            "target_percent": target_percent,
        }
