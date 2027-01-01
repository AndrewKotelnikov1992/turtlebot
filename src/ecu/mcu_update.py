"""Jetson-only updater. No HTTP or ROS interface for submitting firmware."""

import argparse
import base64
import fcntl
import hashlib
import re
import sys
import time
import zlib
from pathlib import Path

import serial

PORT = "/dev/ttyTHS2"
LIMIT = 0x140000
BLOCK = 384


class UpdateError(RuntimeError):
    pass


def validate(image):
    if not (
        1024 <= len(image) <= LIMIT
        and image[0] == 0xE9
        and image[12:14] == b"\x00\x00"
        and image[23] == 1
        and b"OTA=1 SLOT=" in image
    ):
        raise UpdateError("Expected Turtlebot ESP32 application firmware.bin")
    if hashlib.sha256(image[:-32]).digest() != image[-32:]:
        raise UpdateError("Invalid image SHA-256")
    return hashlib.sha256(image).hexdigest()


def receive(port, prefix, timeout):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        raw = port.read_until(b"\n", 512)
        if not raw.endswith(b"\n"):
            continue
        line = raw.decode("ascii", errors="replace").strip()
        if line.startswith("OTA ERR "):
            raise UpdateError(line)
        if line.startswith(prefix):
            return line
    raise TimeoutError("Timed out waiting for " + prefix)


def ask(port, line, prefix, timeout=2):
    port.write(line.encode() + b"\n")
    return receive(port, prefix, timeout)


def health(port, enabled, timeout=6):
    until = time.monotonic() + timeout
    samples = 0
    while time.monotonic() < until:
        line = receive(port, "POS ", max(0.1, until - time.monotonic()))
        if f" FW=2 WD=400 EN={int(enabled)} OTA=1 " not in line:
            continue
        match = re.search(
            r"SLOT=(app[01]) .*?SPD L=([-0-9.]+) mm/s R=([-0-9.]+) mm/s PWR V=([0-9.]+) ",
            line,
        )
        if not match:
            continue
        if not (
            float(match[2]) == float(match[3]) == 0 and 14.4 <= float(match[4]) <= 17
        ):
            raise UpdateError("Check power and wheel speeds: " + line)
        samples += 1
        if samples == 3:
            return match[1]
    raise UpdateError("No matching stationary telemetry")


def send_data(port, image):
    for pos in range(0, len(image), BLOCK):
        chunk = image[pos : pos + BLOCK]
        end = pos + len(chunk)
        packet = (
            f"OTA DATA {pos} {zlib.crc32(chunk):08x} "
            + base64.b64encode(chunk).decode()
        )
        for attempt in range(4):
            try:
                reply = ask(port, packet, "OTA ACK ", 0.8)
            except TimeoutError:
                continue
            if reply == f"OTA ACK {end}":
                break
            if reply != f"OTA ACK {pos}":
                raise UpdateError("Unexpected write offset: " + reply)
        else:
            raise UpdateError(f"Transfer interrupted at {pos}")
        if end == len(image) or end // 65536 != pos // 65536:
            print(f"{end}/{len(image)} bytes", flush=True)


def update(port, image, *, check=False, reinstall=False):
    digest = validate(image)
    slot = health(port, True)
    if ask(port, "OTA INFO", "OTA SLOT ") != f"OTA SLOT {slot} READY":
        raise UpdateError("ESP32 not ready")
    current = ask(port, f"OTA HASH {len(image)}", "OTA SHA256 ", 4).split()[-1]
    print(f"Running {slot}, SHA-256 over {len(image)} bytes: {current}", flush=True)
    if current == digest and not reinstall:
        print("Image already installed, no write")
        return slot
    if check:
        raise UpdateError("Image differs from running firmware")
    other = "app1" if slot == "app0" else "app0"
    try:
        if (
            ask(port, f"OTA BEGIN {len(image)} {digest}", "OTA READY ", 8)
            != "OTA READY " + other
        ):
            raise UpdateError("Invalid target slot")
        send_data(port, image)
        if ask(port, "OTA END", "OTA BOOT ", 6) != "OTA BOOT " + other:
            raise UpdateError("Unexpected boot partition")
    except BaseException:
        try:
            port.write(b"\nOTA ABORT\n")
        except OSError:
            pass
        raise
    print("Waiting for trial boot", flush=True)
    if (
        health(port, False, 12) != other
        or ask(port, "OTA INFO", "OTA SLOT ") != f"OTA SLOT {other} TRIAL"
    ):
        raise UpdateError("No trial firmware. Refusing confirmation")
    if ask(port, f"OTA HASH {len(image)}", "OTA SHA256 ", 4) != "OTA SHA256 " + digest:
        raise UpdateError("Read-back mismatch. Trial will expire")
    if ask(port, "OTA CONFIRM " + digest, "OTA VALID ") != "OTA VALID " + other:
        raise UpdateError("Missing validation response")
    if health(port, True) != other:
        raise UpdateError("Unexpected active slot")
    print(f"Verified {other}, SHA-256: {digest}", flush=True)
    return other


def stationary(s):
    if (
        s["mode"] != "idle"
        or s["armed"]
        or s["cmd"] != [0, 0]
        or s["speed"] != [0, 0]
        or not s["fw"]
        or not s.get("slot")
        or s["odom_age"] is None
        or s["odom_age"] > 0.35
        or not s["voltage"]
        or not 14.4 <= s["voltage"] <= 17
    ):
        raise UpdateError(
            "Need idle robot, UART update firmware, fresh telemetry and at least 14.4 V"
        )


def run(image, **options):
    from home_api import DATA, rpc

    validate(image)
    stationary(rpc("state"))
    with (DATA / "mcu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = rpc("state")
        if status["mode"] != "idle" or status["armed"] or not status.get("updating"):
            raise UpdateError("Maintenance lock not acknowledged")
        # Give the driver time to send STOP, close the serial device and
        # expire all command leases. Do not steal a port still owned by ROS.
        time.sleep(0.65)
        with serial.Serial(
            PORT, 115200, timeout=0.15, write_timeout=1, exclusive=True
        ) as port:
            port.reset_input_buffer()
            slot = update(port, image, **options)
    for _ in range(40):
        time.sleep(0.15)
        status = rpc("state")
        if (
            status.get("slot") == slot
            and status["fw"]
            and status["odom_age"] is not None
            and status["odom_age"] < 0.3
        ):
            print("ROS telemetry restored:", slot, status["voltage"], "V")
            return
    raise UpdateError("Check ROS telemetry after update")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("firmware", help="firmware.bin or - for stdin")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check", action="store_true", help="compare flash without writing"
    )
    group.add_argument(
        "--reinstall", action="store_true", help="also transfer identical images"
    )
    args = parser.parse_args()
    try:
        data = (
            sys.stdin.buffer.read(LIMIT + 1)
            if args.firmware == "-"
            else Path(args.firmware).read_bytes()
        )
        run(data, check=args.check, reinstall=args.reinstall)
    except (OSError, ValueError, UpdateError) as exc:
        sys.exit(f"ESP32 update failed: {exc}")
