"""Isolated test fixture: raw wheel odometry, an LD19 and optional wheel slip."""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

if os.environ.get("ROS_DOMAIN_ID") != "97" or os.path.exists("/dev/ttyTHS2"):
    raise SystemExit("Simulation requires the isolated test container")
folder = Path(os.environ["TB_DATA"])
rclpy.init()
n = Node("test_room")
scan = n.create_publisher(LaserScan, "/ldlidar_node/scan", 5)
odom = n.create_publisher(Odometry, "/wheel/odom", 5)
raw = n.create_publisher(String, "/ESP32_RAW", 5)
x = y = yaw = target_v = target_w = last = 0.0
wheel_pose = None


def cmd(msg):
    global target_v, target_w, last
    target_v, target_w, last = msg.twist.linear.x, msg.twist.angular.z, time.monotonic()


leg_side = gap_start = None
world = None
physical = os.environ.get("TB_TEST_CASE") == "mujoco"
if physical:
    from mj_adapter import PhysicalApartment
    world = PhysicalApartment("/world/home.yaml", json.loads(Path("/scene.json").read_text()),
                              json.loads(os.environ.get("TB_START", "null")))
elif os.environ.get("TB_TEST_CASE") == "apartment":
    from apartment import Apartment
    world = Apartment("/world/home.yaml", json.loads(os.environ.get("TB_START", "null")))
    x, y, yaw = world.pose


def tick():
    global x, y, yaw, leg_side, gap_start, wheel_pose
    # Never feed back the measured velocity as the next motor setpoint.
    v, w = target_v, target_w
    if time.monotonic() - last > 0.25 or (folder / "jam").exists():
        v = w = 0.0
    # ESP32 treats tiny velocities as STOP. Simulate static friction on a rug.
    if abs(v) < 0.01 and abs(w) < 0.1:
        v = w = 0.0
    if (folder / "turn_drag").exists() and not v and abs(w) < 1.25:
        w = 0.0
    if (folder / "drive_drag").exists() and v and abs(v) < 0.085:
        v = w = 0.0
    if (folder / "snag").exists() and v > 0:
        v = w = 0.0
    # The simulated lip needs a higher command to start rolling.
    if (folder / "dock").exists() and x < 0.03 and v < 0.11:
        v = 0.0
    # Unlike a jam, slip advances the encoders while the lidar stays still.
    # Keep wheel coordinates continuous when traction returns.
    slipping = (folder / "slip").exists() or (
        v > 0 and (folder / "slip_forward").exists()
    )
    if physical:
        v, w = world.advance(v, w)
        x, y, yaw = world.wheel_pose
    elif slipping:
        if wheel_pose is None:
            wheel_pose = x, y, yaw
    elif world:
        v, w = world.advance(v, w)
        x, y, yaw = world.pose
    else:
        x += 0.05 * v * math.cos(yaw)
        y += 0.05 * v * math.sin(yaw)
        yaw += 0.05 * w
    if wheel_pose is not None:
        wx, wy, wa = wheel_pose
        wheel_pose = (
            wx + 0.05 * v * math.cos(wa),
            wy + 0.05 * v * math.sin(wa),
            wa + 0.05 * w,
        )
    wx, wy, wa = wheel_pose or (x, y, yaw)
    msg = Odometry()
    msg.header.stamp = n.get_clock().now().to_msg()
    msg.header.frame_id = "wheel_odom"
    msg.child_frame_id = "base_footprint"
    pose = msg.pose.pose
    pose.position.x = wx
    pose.position.y = wy
    pose.orientation.z, pose.orientation.w = math.sin(wa / 2), math.cos(wa / 2)
    msg.twist.twist.linear.x = v
    msg.twist.twist.angular.z = w
    odom.publish(msg)
    voltage = 14.3 if (folder / "low").exists() else 16.0
    raw.publish(String(data=f"POS X=0 FW=2 WD=400 EN=1 PWR V={voltage} I=-0.8 A"))
    m = LaserScan()
    m.header.stamp = msg.header.stamp
    m.header.frame_id = "ldlidar_link"
    m.angle_min = -math.pi
    m.angle_increment = math.tau / 454
    m.angle_max = math.pi
    m.range_min = 0.03
    m.range_max = 10.0 if physical else 15.0
    if world:
        # Run the LD19 at 10 Hz independently of the 20 Hz wheel model.
        if getattr(tick, "skip", False):
            tick.skip = False
            return
        tick.skip = True
        m.ranges = world.scan().astype("float32").tolist()
        scan.publish(m)
        tmp = folder / "metrics.tmp"
        tmp.write_text(json.dumps(world.metrics()))
        tmp.replace(folder / "metrics.json")
        return
    a = yaw + np.arange(455) * m.angle_increment - math.pi
    sx, sy = x - 0.0331 * math.cos(yaw), y - 0.0331 * math.sin(yaw)
    # A hand carry changes the scan without rotating the wheels.
    if (folder / "carried").exists():
        sx += 1.0
        sy += 0.8
    if (folder / "turned").exists():
        a += 1.15 - yaw
        sx, sy = 1.0 - 0.0331 * math.cos(1.15), 0.8 - 0.0331 * math.sin(1.15)
    if (folder / "relocated").exists():
        # Simulate carrying across the doorway with a new heading, no wheel travel.
        a += 1.3
        sx, sy = 2.65 - 0.0331 * math.cos(1.3), -0.78 - 0.0331 * math.sin(1.3)
    dx, dy = np.cos(a), np.sin(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.minimum(
            np.where(dx > 0, (4 - sx) / dx, (-2 - sx) / dx),
            np.where(dy > 0, (2 - sy) / dy, (-2 - sy) / dy),
        )
        wall = (1.5 - sx) / dx
        r = np.where(
            (wall > 0) & (np.abs(sy + wall * dy) > 0.55), np.minimum(r, wall), r
        )
    if (folder / "dock").exists():
        # Station face at x=-0.21, chamfered on both sides.
        rear = dx < -0.75
        face = (sx + 0.21) / -dx[rear]
        wing = (sx + 0.21 - 0.045) / (-dx[rear] - np.abs(dy[rear]))
        hit = np.maximum(face, wing)
        r[rear] = np.where(np.abs(hit * dy[rear]) < 0.092, hit, r[rear])
    if (folder / "dock_edge").exists():
        # A corner catches the left edge of the straight braking corridor.
        with np.errstate(divide="ignore", invalid="ignore"):
            hit = (0.37 - sx) / dx
            side = sy + hit * dy
            r = np.where((hit > 0) & (side > 0.153) & (side < 0.205), np.minimum(r, hit), r)
    if os.environ.get("TB_TEST_CASE") in ("go", "uturn"):
        # A fixed leg on the right, swept by the rear corner during a left pivot.
        if os.environ["TB_TEST_CASE"] == "uturn":
            bx, by = -0.013 - sx, -0.290 - sy
        else:
            bx, by = 0.067 - sx, -0.278 - sy
        along = bx * dx + by * dy
        cross = bx * dy - by * dx
        hit = along - np.sqrt(np.maximum(0, 0.012**2 - cross**2))
        r = np.where((hit > 0) & (np.abs(cross) < 0.012), np.minimum(r, hit), r)
    if (folder / "obstacle").exists():
        r[225:230] = 0.12
    if (folder / "leg").exists():
        # Reveal a thin leg in the rear corner sweep only once the turn starts.
        if leg_side is None and abs(w) > 0.12 and not v:
            leg_side = 58 if w > 0 else 396
        if leg_side is not None:
            r[leg_side - 1 : leg_side + 2] = 0.248
            r[:5] = 0.33  # no safe reverse until the opposite turn
    if (folder / "reverse_gap").exists():
        if gap_start is None and v < -0.05:
            gap_start = time.monotonic()
        if gap_start is not None and time.monotonic() - gap_start < 0.51:
            r[:9] = r[-9:] = math.inf
    if (folder / "rear").exists():
        r[:5] = 0.28
    m.ranges = r.astype("float32").tolist()
    if not (folder / "blind").exists():
        scan.publish(m)


n.create_subscription(TwistStamped, "/drive/validated", cmd, 1)
n.create_timer(0.05, tick)
rclpy.spin(n)
