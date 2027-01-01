"""On-demand camera overlay. No map, drive or ROS interfaces."""

import asyncio
import base64
import json
import time
import urllib.request
from http.client import HTTPException

from starlette.concurrency import run_in_threadpool

FRAME_URL = "http://127.0.0.1:1984/api/frame.jpeg?src=webcam"
MAX_JPEG = 2_000_000
MODEL = "floor-v1"
CLASSES = ("floor", "obstacle", "carpet", "unknown")
# OpenCV PNG encoders expect BGRA.
COLORS = (
    (198, 230, 127, 55),
    (104, 91, 255, 164),
    (102, 190, 255, 146),
    (196, 183, 164, 80),
)


class Unavailable(Exception):
    """A message safe to display in the preview panel."""


def frame_bytes(directory, source, sample):
    if source == "simulation":
        try:
            return (directory / f"sample-{sample}.jpg").read_bytes()
        except OSError as exc:
            raise Unavailable("Пример из симулятора недоступен") from exc
    try:
        with urllib.request.urlopen(FRAME_URL, timeout=2.5) as response:
            return response.read(MAX_JPEG + 1)
    except (OSError, HTTPException) as exc:
        raise Unavailable("Нет кадра с камеры. Проверьте подключение камеры") from exc


def data_url(kind, data):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii")


class VisionPreview:
    def __init__(self, directory):
        self.directory = directory
        self.net = None
        self.lock = None
        self.cache = {}

    def _expire(self, key, result):
        # Release the last image even when all browsers have closed the panel.
        if self.cache.get(key, (None,))[-1] is result:
            del self.cache[key]

    async def preview(self, source, sample):
        # One inference at a time, even with multiple browsers. Wait outside
        # the worker pool so navigation and stop requests always have workers.
        if self.lock is None:
            self.lock = asyncio.Lock()  # Python 3.8 needs a running loop
        key = source, sample if source == "simulation" else 0
        async with self.lock:
            expires, started, result = self.cache.get(key, (0, 0, None))
            if result is None or time.monotonic() >= expires:
                try:
                    started, result = await run_in_threadpool(self._render, *key)
                except Unavailable as exc:
                    started = time.monotonic()
                    result = {"ok": False, "source": source, "error": str(exc)}
                # Coalesce simultaneous requests even if capture took a full
                # camera frame interval. Never refresh the original timestamp.
                self.cache[key] = time.monotonic() + 0.9, started, result
                asyncio.get_running_loop().call_later(0.9, self._expire, key, result)
            if not result["ok"]:
                return result
            # go2rtc JPEGs carry no sensor timestamp. Count from the request
            # for the frame, including capture latency, inference and reuse.
            age = time.monotonic() - started if source == "camera" else 0.0
            return dict(result, age_ms=round(1000 * age, 1))

    def _load(self, cv2):
        path = self.directory / "manifest.json"
        try:
            config = json.loads(path.read_text()) if path.exists() else {}
            threshold = config.get("threshold", 0.6)
            if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
                raise ValueError
            # Keep the optional CPU preview from monopolising the Jetson.
            cv2.setNumThreads(1)
            net = cv2.dnn.readNetFromONNX(str(self.directory / f"{MODEL}.onnx"))
            if net.empty():
                raise ValueError
        except (OSError, ValueError, AttributeError, cv2.error) as exc:
            raise Unavailable("Модель распознавания не загрузилась") from exc
        self.net, self.threshold = net, threshold

    def _render(self, source, sample):
        started = time.monotonic()
        data = frame_bytes(self.directory, source, sample)
        return started, self.analyze(data, source)

    def analyze(self, data, source):
        """Analyse an already captured JPEG. Also used for offline replay."""
        if len(data) > MAX_JPEG or not data.startswith(b"\xff\xd8"):
            raise Unavailable("Не удалось прочитать кадр")
        # Boot and all non-vision endpoints must work without the optional DNN.
        try:
            import cv2
            import numpy as np
        except (ImportError, OSError) as exc:
            raise Unavailable("Для распознавания нужны OpenCV и NumPy") from exc
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise Unavailable("Не удалось прочитать кадр")
            small = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
            # A bright window, status LED or reflections at the rim don't
            # imply visibility of the floor. Never turn black pixels into a
            # confident prediction. Thresholds await real low-light captures.
            if source == "camera":
                lower = cv2.cvtColor(small[120:228, 16:304], cv2.COLOR_BGR2GRAY)
                if np.count_nonzero(lower >= 25) < lower.size * 0.10:
                    return {
                        "ok": True, "source": source, "model": MODEL,
                        "image": data_url("jpeg", data), "dark": True,
                        "warning": "Слишком темно. Нужен свет перед камерой",
                        "mask": None, "classes": None, "inference_ms": None,
                    }
            if self.net is None:
                self._load(cv2)
            blob = cv2.dnn.blobFromImage(small, 1 / 255.0, swapRB=True)
            t = time.monotonic()
            self.net.setInput(blob)
            output = self.net.forward()
            elapsed = time.monotonic() - t
            if output.shape != (1, 4, 60, 80) or not np.isfinite(output).all():
                raise Unavailable("Некорректный результат распознавания")
            # Interpolate logits before choosing the class so boundaries and
            # uncertainty use the same subpixel alignment as the camera.
            logits = cv2.resize(output[0].transpose(1, 2, 0), (320, 240))
            labels = logits.argmax(axis=2).astype(np.uint8)
            logits -= logits.max(axis=2, keepdims=True)
            confidence = 1.0 / np.exp(logits).sum(axis=2)
            labels[confidence < self.threshold] = 3
            fractions = np.bincount(labels.ravel(), minlength=4) / labels.size
            labels = cv2.resize(
                labels, image.shape[1::-1], interpolation=cv2.INTER_NEAREST
            )
            mask = np.asarray(COLORS, dtype=np.uint8)[labels]
            ok, png = cv2.imencode(".png", mask)
            if not ok:
                raise Unavailable("Не удалось сформировать маску")
        except (cv2.error, AttributeError) as exc:
            raise Unavailable("OpenCV не удалось обработать кадр") from exc
        return {
            "ok": True,
            "source": source,
            "model": MODEL,
            "image": data_url("jpeg", data),
            "mask": data_url("png", png),
            "classes": dict(zip(CLASSES, fractions.tolist())),
            "inference_ms": round(elapsed * 1000, 1),
        }
