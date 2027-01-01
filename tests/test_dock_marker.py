import math

import pytest
from dock_marker import DockMarker, observed_station


@pytest.fixture
def status(tmp_path):
    (tmp_path / "home.sock").touch()
    return {
        "pose": [1, 2, math.pi / 2],
        "dock": {"range_m": 0.21, "offset_m": 0.01},
        "map": {"revision": 1},
        "mode": "idle",
        "speed": [0, 0],
        "scan_age": 0.1,
        "odom_age": 0.1,
        "charging_likely": True,
        "mapping": True,
        "saved": False,
        "scan": [],
    }


def observe(marker, status, start):
    for i in range(6):
        marker.update(status, start + i * 0.5)


def test_dock_position_and_relocation(tmp_path, status):
    marker = DockMarker(tmp_path)
    marker.update(status, 0)
    assert marker.visible(status) is None
    observe(marker, status, 1)
    assert marker.visible(status) == pytest.approx([0.99, 1.79])
    original = marker.path.stat().st_mtime_ns
    status["pose"] = [1.01, 2, math.pi / 2]
    observe(marker, status, 5)
    assert marker.path.stat().st_mtime_ns == original
    status["pose"] = [-3, 4, 0]
    for invalid in [
        {"dock": None},
        {"scan_age": 1},
        {"odom_age": 1},
        {"fault": "Нет локализации"},
        {"speed": [0.05, 0]},
        {"mode": "manual"},
        {"charging_likely": False},
    ]:
        observe(marker, {**status, **invalid}, 10)
        assert marker.visible(status) == [0.99, 1.79]
    # The same profile seen at a new position for only an instant is ignored.
    marker.update(status, 15)
    assert marker.visible(status) == [0.99, 1.79]
    observe(marker, status, 16)
    assert marker.visible(status) == [-3.21, 4.01]


def test_dock_survives_save_reload_but_not_different_map(tmp_path, status):
    marker = DockMarker(tmp_path)
    observe(marker, status, 1)
    status["dock"] = None
    status["map"]["revision"] = 55
    restart = DockMarker(tmp_path)
    restart.update(status, 5)
    assert restart.visible(status) == [0.99, 1.79]
    (tmp_path / "home.yaml").write_text("image: floor-1.pgm")
    status["saved"] = True
    restart.update(status, 6)
    status["mapping"] = False
    (tmp_path / "home.sock").unlink()
    (tmp_path / "home.sock").touch()
    reload = DockMarker(tmp_path)
    reload.update(status, 7)
    assert reload.visible(status) == [0.99, 1.79]
    (tmp_path / "home.yaml").write_text("image: floor-2.pgm")
    assert reload.visible(status) is None
    reload.update(status, 8)
    assert reload.visible(status) is None


def test_unpowered_dock_needs_both_chamfers(status):
    status.update(charging_likely=False, dock={"range_m": 0.3, "offset_m": 0.0})
    status["scan"] = [[-0.3, y] for y in [-0.03, 0, 0.03]]
    status["scan"].extend([[-0.32, 0.06], [-0.35, 0.085]])
    assert observed_station(status) is None
    status["scan"].extend([[-0.32, -0.06], [-0.35, -0.085]])
    assert observed_station(status) == pytest.approx([1, 1.7])
