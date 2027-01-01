"""Passive drive trace. Start before the manoeuvre to allow for DDS discovery.

docker exec -i ros2_humble_tx2 bash -c 'source /opt/ros/humble/setup.bash && python3 -u - --seconds 20' < simulation/drive_trace.py > drive.jsonl
python3 simulation/drive_trace.py --summary drive.jsonl --start 2 --end 4

t is monotonic receipt time in seconds since start. stamp_ns is the ROS stamp.
Validated velocities are requests, not PWM or an acknowledgement from the ESP.
Both odometry topics carry encoder twist, so compare their poses instead.
Add --scans to capture only if room geometry may be recorded. Summaries then
fit the end scan to the first in a short (up to 3 s), low-motion window.
"""

import argparse
from functools import partial
import json
import math
import re
import time


SCAN = "/ldlidar_node/scan"
STATUS = re.compile(
    r"\bEN=([01])\b.*?\bENC L=(-?\d+) R=(-?\d+) "
    r"SPD L=([+-]?\d+(?:\.\d+)?) mm/s R=([+-]?\d+(?:\.\d+)?) mm/s\b"
)


def sample(topic, msg, t):
    row = {"t": t, "topic": topic}
    if topic == "/ESP32_RAW":
        match = STATUS.search(msg.data)
        if not match:
            return None
        enabled, left, right, vl, vr = match.groups()
        row.update(enabled=bool(int(enabled)), left_ticks=int(left), right_ticks=int(right),
                   left_mm_s=float(vl), right_mm_s=float(vr))
    elif topic == "/odom/source":
        row["source"] = msg.data
    else:
        stamp = msg.header.stamp
        row["stamp_ns"] = stamp.sec * 1_000_000_000 + stamp.nanosec
        if topic == "/drive/validated":
            row.update(cmd_m_s=msg.twist.linear.x, cmd_rad_s=msg.twist.angular.z)
        elif topic == SCAN:
            # Keep indices of missing beams. NaN and infinity are not JSON.
            row.update(angle_min=msg.angle_min, angle_increment=msg.angle_increment,
                       scan_time_s=msg.scan_time,
                       ranges=[round(r, 4) if math.isfinite(r) else None for r in msg.ranges])
        else:
            pose = msg.pose.pose
            q = pose.orientation
            row.update(x_m=pose.position.x, y_m=pose.position.y,
                       yaw_rad=2 * math.atan2(q.z, q.w))
    if all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
        return row
    return None


def displacement(first, last):
    dx, dy = last["x_m"] - first["x_m"], last["y_m"] - first["y_m"]
    a = first["yaw_rad"]
    return {
        "forward_mm": round(1000 * (dx * math.cos(a) + dy * math.sin(a)), 2),
        "net_mm": round(1000 * math.hypot(dx, dy), 2),
        "turn_rad": round(math.remainder(last["yaw_rad"] - a, math.tau), 5),
    }


def scan_motion(scans, wheel):
    """Zero-seeded ICP independent of wheel travel. Compare only near the scan midpoints."""
    result = {"samples": len(scans), "status": "insufficient_scans"}
    if len(scans) < 2:
        return result
    # LD19 stamps completed revolutions, as in robot_bringup.odometry.
    stamps = [s["stamp_ns"] - round(1e9 * min(.09, max(0., s["scan_time_s"] / 2)))
              for s in scans]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        return dict(result, status="invalid_scan_timing")
    result["span_s"] = (stamps[-1] - stamps[0]) / 1e9
    if result["span_s"] > 3:
        return dict(result, status="select_shorter_window")

    import sys
    from pathlib import Path

    bringup = str(Path(__file__).resolve().parents[1] / "src/ecu/ros2_ws/src/robot_bringup")
    if bringup not in sys.path:
        sys.path.insert(0, bringup)
    try:
        from robot_bringup.fusion import Reference
        from robot_bringup.motion import coverage, project
    except ModuleNotFoundError as e:
        return dict(result, status="missing_dependency", module=e.name)

    first, last = (project([math.nan if r is None else r for r in s["ranges"]],
                           s["angle_min"], s["angle_increment"]) for s in (scans[0], scans[-1]))
    if not coverage(first) or not coverage(last):
        return dict(result, status="insufficient_coverage")
    fit = Reference(first).fit(last, (0., 0., 0.))
    if fit is None:
        return dict(result, status="no_reliable_fit")
    (x, y, yaw), score = fit
    result.update(status="ok", score=round(float(score), 4), forward_mm=round(float(x) * 1000, 2),
                  lateral_mm=round(float(y) * 1000, 2), turn_rad=round(float(yaw), 5))
    if wheel:
        a, b = (min(wheel, key=lambda stamp: abs(stamp - t)) for t in (stamps[0], stamps[-1]))
        error = max(abs(a - stamps[0]), abs(b - stamps[-1]))
        if a < b and error <= 80_000_000:
            result.update(wheel_forward_mm=displacement(wheel[a], wheel[b])["forward_mm"],
                          max_stamp_error_ms=round(error / 1e6, 2))
    return result


def compare(rows, start=0, end=math.inf):
    """Compare net motion over the same pair of source stamps, not path length."""
    wheel, fused = {}, {}
    poses = {"/wheel/odom": wheel, "/odom": fused}
    raw, commands, sources, scans = [], [], set(), []
    for row in rows:
        if not start <= row["t"] <= end:
            continue
        topic = row["topic"]
        if topic in poses:
            poses[topic][row["stamp_ns"]] = row
        elif topic == "/ESP32_RAW":
            raw.append(row)
        elif topic == "/drive/validated":
            commands.append(row["cmd_m_s"])
        elif topic == "/odom/source":
            sources.add(row["source"])
        elif topic == SCAN:
            scans.append(row)
    stamps = sorted(wheel.keys() & fused.keys())
    result = {
        "paired_poses": len(stamps), "wheel": None, "fused": None,
        "commands": len(commands), "peak_cmd_m_s": max(commands, key=abs, default=None),
        "raw_samples": len(raw), "enabled_samples": sum(r["enabled"] for r in raw),
        "delta_ticks": None, "sources": sorted(sources),
        "lidar": scan_motion(scans, wheel),
    }
    if len(stamps) >= 2:
        a, b = stamps[0], stamps[-1]
        result.update(span_s=(b - a) * 1e-9, wheel=displacement(wheel[a], wheel[b]),
                      fused=displacement(fused[a], fused[b]))
    if len(raw) >= 2:
        # Firmware strings have no ROS stamp and cover their own receipt interval.
        result["raw_span_s"] = raw[-1]["t"] - raw[0]["t"]
        result["delta_ticks"] = {
            side: raw[-1][side + "_ticks"] - raw[0][side + "_ticks"]
            for side in ("left", "right")
        }
    return result


def capture(seconds, scans=False):
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = Node("drive_trace", enable_rosout=False, start_parameter_services=False)

    def receive(topic, msg):
        row = sample(topic, msg, time.monotonic() - started)
        if row is not None:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

    try:
        if scans:
            from sensor_msgs.msg import LaserScan
            node.create_subscription(LaserScan, SCAN, partial(receive, SCAN), qos_profile_sensor_data)
        for topic, kind in (("/drive/validated", TwistStamped), ("/ESP32_RAW", String),
                            ("/wheel/odom", Odometry), ("/odom", Odometry), ("/odom/source", String)):
            node.create_subscription(kind, topic, partial(receive, topic), qos_profile_sensor_data)
        started = time.monotonic()
        while rclpy.ok():
            remaining = started + seconds - time.monotonic()
            if remaining <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(remaining, 0.1))
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=20, help="capture duration (0–300 s)")
    parser.add_argument("--scans", action="store_true", help="also record room geometry from the LD19")
    parser.add_argument("--summary", type=argparse.FileType("r"), help="read a JSONL file or - offline")
    parser.add_argument("--start", type=float, default=0, help="summary start (s)")
    parser.add_argument("--end", type=float, default=math.inf, help="summary end (s)")
    args = parser.parse_args()
    if args.summary is not None:
        if not 0 <= args.start < args.end:
            parser.error("expected 0 <= start < end")
        with args.summary as stream:
            print(json.dumps(compare(map(json.loads, stream), args.start, args.end), indent=2))
    else:
        if not 0 < args.seconds <= 300:
            parser.error("expected 0 < seconds <= 300")
        capture(args.seconds, args.scans)


if __name__ == "__main__":
    main()
