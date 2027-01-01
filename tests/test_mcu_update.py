"""Fault injection for the Jetson side of the UART updater."""

import base64
import hashlib
import zlib
from collections import deque

import mcu_update as ota
import pytest


def binary():
    raw = bytearray(1648)
    raw[0] = 0xE9
    raw[23] = 1
    raw[64:75] = b"OTA=1 SLOT="
    return bytes(raw) + hashlib.sha256(raw).digest()


class Port:
    def __init__(self, fail=""):
        self.slot = "app0"
        self.trial = False
        self.fail = fail
        self.pending = deque()
        self.image = bytearray()
        self.sent = []
        self.confirmed = False
        self.duplicate = False

    def read_until(self, term, size):
        if self.pending:
            reply = self.pending.popleft()
            if reply is None:
                raise TimeoutError
            return reply.encode() + term
        return f"POS X=0 FW=2 WD=400 EN={int(not self.trial)} OTA=1 SLOT={self.slot} GEO=68,68,212 SPD L=0 mm/s R=0 mm/s PWR V=16.1 I=-0.7 A\r\n".encode()

    def write(self, raw):
        line = raw.decode().strip()
        self.sent.append(line)
        _, op, *args = line.split()
        reply = self.pending.append
        if op == "INFO":
            reply("OTA SLOT " + self.slot + (" TRIAL" if self.trial else " READY"))
        elif op == "HASH":
            digest = hashlib.sha256(self.image).hexdigest()
            reply("OTA SHA256 " + ("0" * 64 if self.fail == "readback" else digest))
        elif op == "BEGIN":
            self.expected = args[1]
            reply("OTA READY app1")
        elif op == "DATA":
            pos, crc, payload = args
            chunk = base64.b64decode(payload, validate=True)
            assert zlib.crc32(chunk) == int(crc, 16)
            if self.fail == "disconnect":
                reply(None)
                return
            if self.fail == "crc":
                self.fail = ""
                reply("OTA ACK " + pos)
                return
            if int(pos) == len(self.image):
                self.image.extend(chunk)
            else:
                self.duplicate = True
            if self.fail == "lost":
                self.fail = ""
                reply(None)
            else:
                reply("OTA ACK " + str(len(self.image)))
        elif op == "END":
            assert hashlib.sha256(self.image).hexdigest() == self.expected
            if self.fail == "flash":
                reply("OTA ERR SHA256")
                return
            self.slot = "app1"
            self.trial = True
            reply("OTA BOOT app1")
        elif op == "CONFIRM":
            assert args == [self.expected] and self.trial
            self.trial = False
            self.confirmed = True
            reply("OTA VALID app1")
        elif op != "ABORT":
            raise AssertionError(line)


@pytest.mark.parametrize("fail", ["", "lost", "crc"])
def test_retry(fail):
    p = Port(fail)
    assert ota.update(p, binary()) == "app1"
    assert p.confirmed and p.image == binary()
    assert p.duplicate == (fail == "lost")
    p.sent.clear()
    assert ota.update(p, binary()) == "app1"
    assert not any("BEGIN" in line for line in p.sent)


@pytest.mark.parametrize("fail", ["disconnect", "flash", "readback"])
def test_unconfirmed(fail):
    p = Port(fail)
    with pytest.raises(ota.UpdateError):
        ota.update(p, binary())
    assert not p.confirmed
    if fail != "readback":
        assert p.slot == "app0" and p.sent[-1] == "OTA ABORT"


def test_reject_invalid_or_truncated_image():
    p = Port()
    for data in [b"", binary()[:-1], binary() + b"\x00", bytes(ota.LIMIT + 1)]:
        with pytest.raises(ota.UpdateError):
            ota.update(p, data)
    assert not p.sent


def test_preconditions():
    state = {
        "mode": "idle",
        "cmd": [0, 0],
        "speed": [0, 0],
        "fw": True,
        "armed": False,
        "slot": "app0",
        "odom_age": 0.1,
        "voltage": 16,
    }
    ota.stationary(state)
    for k, v in [
        ("mode", "navigate"),
        ("armed", True),
        ("voltage", 13),
        ("slot", None),
        ("speed", [0.1, 0]),
        ("odom_age", 1),
    ]:
        with pytest.raises(ota.UpdateError):
            ota.stationary({**state, k: v})
