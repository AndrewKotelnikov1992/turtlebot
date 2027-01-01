"""Stationary LD19 scan pairs and encoder counts. Never sends a drive command."""

import json
import math
import os
import socket
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

TICKS = 330
DATA = Path(os.environ.get("TB_DATA", "/data"))


def predict(ticks, geometry):
    left, right = np.array(ticks) * math.pi / TICKS * np.asarray(geometry[:2])
    a = (right - left) / geometry[2]
    d = (left + right) * 0.0005 * np.sinc(a / math.tau)
    return np.array([d * math.cos(a / 2), d * math.sin(a / 2), a])


def match(reference, current, guess):
    """Point-to-line ICP in axle coordinates, rejecting short/parallel surfaces."""
    tree = cKDTree(reference)
    pose = np.array(guess, dtype=float)
    for _ in range(20):
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        rotated = np.asarray(current) @ np.array([[c, s], [-s, c]])
        points = rotated + [x, y]
        distance, idx = tree.query(points, k=5)
        local = np.asarray(reference)[idx]
        center = local.mean(axis=1)
        local -= center[:, None, :]
        eig, vec = np.linalg.eigh(local.transpose(0, 2, 1) @ local)
        normals = vec[:, :, 0]
        residual = ((points - center) * normals).sum(axis=1)
        good = (
            (distance[:, 4] < 0.16)
            & (eig[:, 0] < 0.08 * eig[:, 1])
            & (np.abs(residual) < 0.07)
        )
        if good.sum() < max(60, len(current) * 0.35):
            raise ValueError("Недостаточно общих поверхностей")
        jac = np.column_stack(
            (normals, rotated[:, 0] * normals[:, 1] - rotated[:, 1] * normals[:, 0])
        )[good]
        if np.linalg.cond(jac) > 35:
            raise ValueError("Нужны стены в разных направлениях")
        err = residual[good]
        weight = 1 / np.sqrt(1 + (err / 0.015) ** 2)
        step = np.linalg.lstsq(jac * weight[:, None], -err * weight, rcond=None)[0]
        pose += step
        if np.linalg.norm(step) < 1e-5:
            break
    if (
        np.median(abs(err)) > 0.012
        or np.linalg.norm(pose - guess) > 0.14
        or np.linalg.norm(step) > 0.002
    ):
        raise ValueError("Сканы не сошлись")
    return pose


def solve(samples):
    ticks = np.asarray([s[0] for s in samples])
    poses = np.asarray([s[1] for s in samples])
    if (
        len(samples) < 8
        or (np.abs(poses[:, 0]) > 0.2).sum() < 3
        or (poses[:, 2] > 0.35).sum() < 2
        or (poses[:, 2] < -0.35).sum() < 2
    ):
        raise ValueError(
            "Нужно минимум 8 участков, включая 3 прямых и по 2 поворота в каждую сторону"
        )

    def residual(g):
        return (np.array([predict(t, g) for t in ticks]) - poses) * [1000, 1000, 110]

    result = least_squares(
        lambda g: residual(g).ravel(),
        [68, 68, 212.94],
        loss="soft_l1",
        f_scale=3,
        bounds=([60, 60, 185], [76, 76, 240]),
    )
    errors = np.linalg.norm(residual(result.x), axis=1)
    if (
        not result.success
        or result.active_mask.any()
        or np.linalg.cond(result.jac) > 40
        or np.percentile(errors, 85) > 12
    ):
        raise ValueError("Нестабильная оценка. Повторите на ровном полу")
    return result.x, np.median(errors)


def sample():
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.bind("")
        sock.settimeout(2)
        sock.sendto(
            json.dumps({"op": "sample", "time": time.monotonic()}).encode(),
            str(DATA / "home.sock"),
        )
        msg = json.loads(sock.recv(100000))
        if "error" in msg:
            raise ValueError(msg["error"])
        return msg


def main():
    pairs = []
    print(
        "Остановите робот. Между снимками проезжайте прямо 25–45 см или поворачивайте на месте на 30–55°."
    )
    previous = None
    while True:
        action = input("Enter — снимок, r — новая исходная точка, q — расчёт: ").strip()
        if action == "q":
            break
        if action == "r":
            previous = None
            continue
        try:
            a = sample()
            time.sleep(0.45)
            b = sample()
            if a["ticks"] != b["ticks"]:
                raise ValueError("Колёса ещё вращаются")
            if previous:
                ticks = np.subtract(b["ticks"], previous["ticks"])
                guess = predict(ticks, b["geometry"])
                if not (
                    0.18 < abs(guess[0]) < 0.6
                    and abs(guess[2]) < 0.15
                    or 0.25 < abs(guess[2]) < 1.3
                    and abs(guess[0]) < 0.035
                ):
                    previous = b
                    raise ValueError(
                        "Нужен прямой участок или поворот на месте. Исходная точка обновлена"
                    )
                pairs.append((ticks, match(previous["scan"], b["scan"], guess)))
            previous = b
            print("Принято участков", len(pairs))
        except ValueError as exc:
            print(exc)
    g, error = solve(pairs)
    print("Медианная невязка, мм", round(error, 2))
    print("Рекомендация без записи в ESP32: SET_GEOMETRY", *(f"{v:.3f}" for v in g))


if __name__ == "__main__":
    main()
