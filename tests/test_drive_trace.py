"""Drive trace decoding and offline analysis without a ROS installation."""
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from drive_trace import compare, main, sample


LINE = ("POS X=206.82 Y=12.12 Th=0.87 FW=2 WD=400 EN=1 OTA=1 SLOT=app0 "
        "GEO=68.000,68.000,212.940 PULSE=-1 ENC L=-175 R=461 "
        "SPD L=-32.10 mm/s R=0.00 mm/s PWR V=15.485 I=-0.968 A")


def pose(topic, t, sec, y, angle=math.pi / 2):
    p = NS(position=NS(x=0.8, y=y),
           orientation=NS(z=math.sin(angle / 2), w=math.cos(angle / 2)))
    return sample(topic, NS(header=NS(stamp=NS(sec=sec, nanosec=42)), pose=NS(pose=p)), t)


def test_esp_selected_fields_and_signed_tick_delta():
    first = sample("/ESP32_RAW", NS(data=LINE), 0.1)
    assert first == {"topic": "/ESP32_RAW", "t": 0.1, "enabled": True,
                     "left_ticks": -175, "right_ticks": 461, "left_mm_s": -32.1, "right_mm_s": 0.0}
    new = LINE.replace("EN=1", "EN=0").replace("L=-175 R=461", "L=-221 R=416")
    result = compare([first, sample("/ESP32_RAW", NS(data=new), 1.1)])
    assert result["delta_ticks"] == {"left": -46, "right": -45}
    assert result["enabled_samples"] == 1
    assert result["raw_span_s"] == pytest.approx(1.0)
    assert sample("/ESP32_RAW", NS(data="OK: Robot velocity set"), 1.2) is None
    assert sample("/ESP32_RAW", NS(data=LINE.split("SPD")[0]), 1.3) is None


def test_velocity_is_a_request_only():
    msg = NS(header=NS(stamp=NS(sec=10, nanosec=42)), twist=NS(linear=NS(x=-0.04), angular=NS(z=0.0)))
    request = sample("/drive/validated", msg, 0.5)
    assert request == {"topic": "/drive/validated", "t": 0.5, "stamp_ns": 10_000_000_042,
                       "cmd_m_s": -0.04, "cmd_rad_s": 0.0}
    result = compare([request, sample("/odom/source", NS(data="slip"), 0.6)])
    assert result["sources"] == ["slip"]
    assert result["peak_cmd_m_s"] == -0.04
    assert result["wheel"] is result["fused"] is result["delta_ticks"] is None
    msg.twist.linear.x = math.nan
    assert sample("/drive/validated", msg, 1) is None


def test_reverse_uses_matching_stamps_in_receipt_window():
    rows = [pose("/wheel/odom", 0.99, 9, 1), pose("/odom", 1, 9, 1),
            pose("/wheel/odom", 1.1, 10, 0.2), pose("/odom", 1.2, 10, -0.4),
            pose("/wheel/odom", 2, 11, 0.17), pose("/odom", 2.1, 11, -0.4),
            pose("/wheel/odom", 2.2, 12, 0.1), pose("/odom", 2.3, 12, -0.5)]
    result = compare(rows, 1, 2.2)
    assert result["paired_poses"] == 2
    assert result["span_s"] == pytest.approx(1.0)
    assert result["wheel"] == {"forward_mm": -30.0, "net_mm": 30.0, "turn_rad": 0.0}
    assert result["fused"]["net_mm"] == 0
    assert compare(rows, 1, 2)["wheel"] is None


def test_turn_wraps_at_pi():
    rows = [pose(topic, i, i, 0, angle) for topic in ("/wheel/odom", "/odom")
            for i, angle in enumerate([math.pi - 0.02, -math.pi + 0.03])]
    assert compare(rows)["fused"]["turn_rad"] == pytest.approx(0.05)


@pytest.mark.parametrize("seconds", ["0", "-1", "301", "inf", "nan"])
def test_capture_rejects_unbounded_or_invalid_duration_before_ros(monkeypatch, seconds):
    monkeypatch.setattr(sys, "argv", ["drive_trace.py", "--seconds", seconds])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def scan(t, sec, shift=0.):
    # Ray intersections with a rectangular room. LD19 sits 33.1 mm behind the axle.
    ranges = []
    for i in range(455):
        angle = math.tau * i / 455
        x = shift - .0331
        dx, dy = math.cos(angle), math.sin(angle)
        ranges.append(min(((3 if dx > 0 else -2) - x) / dx, 1.4 / max(abs(dy), 1e-8)))
    ranges[2:4] = [math.nan, math.inf]
    msg = NS(header=NS(stamp=NS(sec=sec, nanosec=50_000_042)), angle_min=0.,
             angle_increment=math.tau / 455, scan_time=.1, ranges=ranges)
    return sample("/ldlidar_node/scan", msg, t)


@pytest.mark.parametrize("shift", [0., -.03, .035])
def test_scan_fit_is_independent_of_wheels_and_aligns_to_scan_midpoints(shift):
    rows = [scan(.1, 10), pose("/wheel/odom", .12, 10, .2),
            scan(1.1, 11, shift), pose("/wheel/odom", 1.12, 11, .13)]
    assert rows[0]["ranges"][2:4] == [None, None]
    result = compare(json.loads(json.dumps(rows, allow_nan=False)))["lidar"]
    assert result["status"] == "ok" and result["score"] > .9
    assert result["forward_mm"] == pytest.approx(shift * 1000, abs=.2)
    assert result["wheel_forward_mm"] == -70.
    assert result["max_stamp_error_ms"] == 0.
    assert result["span_s"] == 1.


def test_unusable_scans_do_not_imply_zero_motion():
    a, b = scan(0, 1), scan(1, 2)
    assert compare([a, b], .5, 1)["lidar"]["status"] == "insufficient_scans"
    assert compare([a, a])["lidar"]["status"] == "invalid_scan_timing"
    assert compare([a, scan(4, 5)])["lidar"]["status"] == "select_shorter_window"
    b["ranges"][50:] = [None] * 405
    result = compare([a, b])["lidar"]
    assert result["status"] == "insufficient_coverage" and "forward_mm" not in result
    a["ranges"] = b["ranges"] = [2.] * 455  # Rotationally ambiguous circle.
    assert compare([a, b])["lidar"]["status"] == "no_reliable_fit"


def test_offline_scan_summary_from_simulation_directory():
    rows = [scan(0, 10), scan(1, 11, -.03), scan(5, 15)]
    run = subprocess.run([sys.executable, "drive_trace.py", "--summary", "-", "--end", "1.5"],
                         cwd=Path(__file__).resolve().parents[1] / "simulation",
                         input="\n".join(map(json.dumps, rows)), text=True, capture_output=True, check=True)
    result = json.loads(run.stdout)["lidar"]
    assert result["forward_mm"] == pytest.approx(-30., abs=.2)
    assert "wheel_forward_mm" not in result
