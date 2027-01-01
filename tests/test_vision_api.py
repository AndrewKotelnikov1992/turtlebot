"""Passive camera API tests. No camera, ROS process or robot is required."""

import asyncio
import base64
import io
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import home_api
import pytest
import vision
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(home_api, "DATA", tmp_path)
    monkeypatch.setattr(home_api, "CODE", tmp_path / "code")
    monkeypatch.setattr(home_api, "ROOT", tmp_path)
    (tmp_path / "vision_assets").mkdir()

    def forbidden(*args, **kwargs):
        pytest.fail("A preview must never contact ROS or the motor controller")

    monkeypatch.setattr(home_api, "rpc", forbidden)
    app = FastAPI()
    home_api.install(app, forbidden)
    # No lifespan, so the independent background navigation monitor stays off.
    client = TestClient(app)
    yield client
    client.close()


def pair(client):
    code = home_api.CODE.read_text().strip()
    assert client.post("/api/pair", json={"code": code}).is_success


def test_preview_is_authenticated_same_origin_and_validated(api, monkeypatch):
    def forbidden(*args):
        pytest.fail("Invalid requests must not access the camera")

    monkeypatch.setattr(vision.VisionPreview, "_render", forbidden)
    url = "/api/vision"
    assert api.get(url).status_code == 401
    pair(api)
    assert api.get(url, headers={"Origin": "https://other"}).status_code == 403
    for query in ("source=file", "sample=../1", "sample=3", "sample=-1"):
        assert api.get(f"{url}?{query}").status_code == 422


def test_preview_dependency_failure_does_not_break_other_routes(api, monkeypatch):
    pair(api)
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setattr(vision, "frame_bytes", lambda *args: b"\xff\xd8")
    response = api.get("/api/vision")
    assert response.headers["cache-control"] == "no-store"
    payload = response.json()
    assert not payload["ok"] and payload["source"] == "camera"
    assert "OpenCV" in payload["error"]
    pair(api)


def test_simultaneous_clients_share_a_single_worker(tmp_path, monkeypatch):
    tasks = []
    gate = threading.Event()
    active = threading.Event()
    preview = vision.VisionPreview(tmp_path)

    def render(source, sample):
        tasks.append((source, sample))
        active.set()
        assert gate.wait(3)
        return vision.time.monotonic(), {"ok": True, "source": source}

    monkeypatch.setattr(preview, "_render", render)

    async def run():
        requests = [
            asyncio.create_task(preview.preview("camera", i % 3)) for i in range(8)
        ]
        assert await asyncio.get_running_loop().run_in_executor(None, active.wait, 2)
        assert not any(task.done() for task in requests)
        gate.set()
        assert all(item["ok"] for item in await asyncio.gather(*requests))

    asyncio.run(run())
    assert tasks == [("camera", 0)]


@pytest.fixture
def inference(monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    directory = tmp_path / "vision_assets"
    directory.mkdir(exist_ok=True)
    net = SimpleNamespace(inputs=[], output=np.zeros((1, 4, 60, 80), np.float32))
    net.empty = lambda: False
    net.setInput = net.inputs.append
    net.forward = lambda: net.output
    for i in range(3):
        net.output[0, i, :, i * 20 : (i + 1) * 20] = 9.0
    # The last stripe weakly favours "floor". It must become "unknown".
    net.output[0, 0, :, 60:] = 1.4
    monkeypatch.setattr(cv2, "setNumThreads", lambda number: None)
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda name: net)
    image = np.full((480, 640, 3), (9, 20, 250), dtype=np.uint8)
    net.jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    (directory / "sample-2.jpg").write_bytes(net.jpeg)
    return net


def test_simulation_uses_real_preprocessing_and_aligned_transparent_mask(
    api, inference, monkeypatch
):
    import cv2
    import numpy as np

    pair(api)
    monkeypatch.setattr(
        vision.urllib.request, "urlopen", lambda *a, **k: pytest.fail("camera")
    )
    url = "/api/vision?source=simulation&sample="
    assert not api.get(url + "0").json()["ok"]
    payload = api.get(url + "2").json()
    assert payload["source"] == "simulation" and payload["ok"]
    assert payload["age_ms"] == 0 and payload["inference_ms"] >= 0
    assert payload["model"] == "floor-v1"
    assert base64.b64decode(payload["image"].split(",")[1]) == inference.jpeg
    (blob,) = inference.inputs
    assert blob.shape == (1, 3, 240, 320)
    np.testing.assert_allclose(
        blob[0, :, 0, 0], np.array([250, 20, 9]) / 255, atol=0.01
    )
    rgba = base64.b64decode(payload["mask"].split(",")[1])
    mask = cv2.imdecode(np.frombuffer(rgba, np.uint8), cv2.IMREAD_UNCHANGED)
    assert mask.shape == (480, 640, 4)
    assert mask[100, 80::160].tolist() == [list(color) for color in vision.COLORS]
    assert set(payload["classes"]) == set(vision.CLASSES)
    assert sum(payload["classes"].values()) == pytest.approx(1)
    assert payload["classes"]["unknown"] == pytest.approx(0.25, abs=0.01)


def test_camera_age_expiry_and_failure_never_fall_back_to_simulation(
    api, inference, monkeypatch
):
    pair(api)
    now = [0.0]
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        if len(calls) > 1:
            raise TimeoutError
        now[0] += 0.1
        return io.BytesIO(inference.jpeg)

    monkeypatch.setattr(vision, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(vision.urllib.request, "urlopen", fetch)
    url = "/api/vision"
    first = api.get(url).json()
    assert first["ok"] and first["age_ms"] == 100
    now[0] += 0.4
    assert api.get(url + "?sample=2").json()["age_ms"] == 500
    now[0] += 1
    failed = api.get(url).json()
    assert not failed["ok"] and failed["source"] == "camera"
    assert "image" not in failed and "mask" not in failed
    assert calls == [vision.FRAME_URL, vision.FRAME_URL]


def test_dark_floor_skips_prediction_even_under_a_bright_window(inference, tmp_path, monkeypatch):
    import cv2
    import numpy as np

    preview = vision.VisionPreview(tmp_path / "vision_assets")
    image = np.full((240, 320, 3), 9, np.uint8)
    image[:105] = 160
    image[162:174, 167:179] = 255
    dark = cv2.imencode(".jpg", image)[1].tobytes()
    frames = iter([inference.jpeg, dark, inference.jpeg])
    monkeypatch.setattr(vision, "frame_bytes", lambda *args: next(frames))
    assert preview._render("camera", 0)[1]["mask"]
    _, result = preview._render("camera", 0)
    assert result["ok"] and result["dark"] and "Слишком темно" in result["warning"]
    assert result["mask"] is result["classes"] is result["inference_ms"] is None
    assert base64.b64decode(result["image"].split(",")[1]) == dark
    assert preview._render("camera", 0)[1]["mask"]
    assert len(inference.inputs) == 2


def test_threshold_and_invalid_output(api, inference, tmp_path):
    pair(api)
    directory = tmp_path / "vision_assets"
    (directory / "manifest.json").write_text('{"threshold": 0.5}')
    url = "/api/vision?source=simulation&sample="
    assert api.get(url + "2").json()["classes"]["unknown"] < 0.01
    (directory / "sample-1.jpg").write_bytes(inference.jpeg)
    inference.output[0, 0, 0, 0] = float("nan")
    assert not api.get(url + "1").json()["ok"]


def test_shipped_onnx_runs_on_each_simulated_example(monkeypatch):
    pytest.importorskip("cv2")
    assets = Path(vision.__file__).with_name("vision_assets")
    if not assets.is_dir():
        pytest.skip("Optional trained camera assets are not installed")
    preview = vision.VisionPreview(assets)
    monkeypatch.setattr(
        vision.urllib.request, "urlopen", lambda *a, **k: pytest.fail("camera")
    )
    images = set()
    for sample in range(3):
        _, result = preview._render("simulation", sample)
        assert result["source"] == "simulation" and result["ok"]
        assert result["mask"].startswith("data:image/png;base64,")
        assert sum(result["classes"].values()) == pytest.approx(1)
        images.add(result["image"])
    assert len(images) == 3
