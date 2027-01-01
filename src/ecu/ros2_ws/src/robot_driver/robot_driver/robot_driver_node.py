"""One owner of UART. Only stamped, expiring velocity commands can drive the wheels."""

import fcntl
import math
import os
import re
import time
from pathlib import Path

import rclpy
import serial
from geometry_msgs.msg import Pose2D, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

TELEMETRY = re.compile(
    r"^POS X=(-?[\d.]+) Y=(-?[\d.]+) Th=(-?[\d.]+) .*?SPD L=(-?[\d.]+) mm/s R=(-?[\d.]+) mm/s"
)
STOP = "SET_ROBOT_VELOCITY 0 0"
# ESP32 v2 loses feedforward tuning on reboot. Reapply once while stationary.
DRIVE_GAINS = "SET_COEFF 1.1 1.3 0.01 0.65"


class RobotDriverNode(Node):
    def __init__(self):
        super().__init__("robot_driver")
        port = self.declare_parameter("port", "/dev/ttyTHS2").value
        # Exclusive flock held by the Jetson updater pauses just this device.
        # The host and the container share the same /data inode.
        self.update_lock = (Path(os.getenv("TB_DATA", "/data")) / "mcu.lock").open("a")
        self.ser = serial.Serial(
            None, baudrate=115200, timeout=0, write_timeout=0.05, exclusive=True
        )
        self.ser.port = port
        self.retry_at = 0.0
        self.buffer = b""
        self.enabled_at = self.deadline = 0.0
        self.gains_pending = True
        self.base_mm = 212.94
        self.port_ready()
        self.create_subscription(TwistStamped, "/drive/validated", self.drive, 1)
        self.create_subscription(Pose2D, "/set_pose", self.pose, 1)
        self.create_subscription(String, "/SET_LED", self.led, 1)
        self.create_subscription(String, "/SET_COEFF", self.coeff, 1)
        self.create_subscription(String, "/SET_GEOMETRY", self.geometry, 1)
        self.create_subscription(String, "/SHUTDOWN", self.shutdown, 1)
        self.odom = self.create_publisher(Odometry, "/wheel/odom", 5)
        self.raw = self.create_publisher(String, "/ESP32_RAW", 10)
        self.create_timer(0.01, self.tick)

    def port_ready(self):
        try:
            fcntl.flock(self.update_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            if self.ser.is_open:
                self.deadline = self.enabled_at = 0.0
                self.buffer = b""
                self.send(STOP)
                self.ser.close()
                self.get_logger().info("UART released for ESP32 update")
            return False
        try:
            if not self.ser.is_open and time.monotonic() >= self.retry_at:
                try:
                    self.ser.open()
                    self.gains_pending = True
                    self.send(STOP)
                    self.get_logger().info("UART connected")
                except serial.SerialException as exc:
                    self.ser.close()
                    self.retry_at = time.monotonic() + 1
                    self.get_logger().warning(str(exc))
            return self.ser.is_open
        finally:
            fcntl.flock(self.update_lock, fcntl.LOCK_UN)

    def send(self, line):
        if self.ser.is_open:
            self.ser.write((line + "\n").encode("ascii"))

    def led(self, msg):
        if msg.data in ("CHARGE_LED 0", "CHARGE_LED 1", "SET_LED 40 red") or re.fullmatch(
            r"SET_LED (?:0|255) (?:white|off|black)", msg.data
        ):
            self.send(msg.data)

    def geometry(self, msg):
        if self.deadline or time.monotonic() - self.enabled_at > 0.35:
            return
        if re.fullmatch(r"SET_GEOMETRY(?: [0-9]{2,3}(?:[.][0-9]{1,3})?){3}", msg.data):
            left, right, track = map(float, msg.data.split()[1:])
            if 60 <= left <= 76 and 60 <= right <= 76 and 185 <= track <= 240:
                self.send(msg.data)

    def coeff(self, msg):
        parts = msg.data.split()
        if (
            len(parts) == 5
            and parts[0] == "SET_COEFF"
            and all(
                re.fullmatch(r"\d+(?:\.\d+)?", p) and float(p) <= 20 for p in parts[1:]
            )
        ):
            self.send(" ".join(parts))
            self.gains_pending = False

    def pose(self, msg):
        if not self.deadline and all(
            math.isfinite(x) for x in (msg.x, msg.y, msg.theta)
        ):
            self.send(f"SET_POSE {msg.x * 1000:.2f} {msg.y * 1000:.2f} {msg.theta:.3f}")

    def shutdown(self, msg):
        if msg.data == "SHUTDOWN":
            self.deadline = self.enabled_at = 0.0
            self.send("SHUTDOWN")

    def drive(self, msg):
        now = time.monotonic()
        v, w = msg.twist.linear.x, msg.twist.angular.z
        age = (
            self.get_clock().now().nanoseconds * 1e-9
            - msg.header.stamp.sec
            - msg.header.stamp.nanosec * 1e-9
        )
        if not (
            -0.02 <= age < 0.18
            and now - self.enabled_at < 0.35
            and abs(w) <= 1.6
            and abs(v) * 1000 + abs(w) * self.base_mm / 2 <= 500.001
            and (v or w)
        ):
            self.deadline = 0.0
            self.send(STOP)
            return
        self.deadline = now + 0.2
        self.send(f"SET_ROBOT_VELOCITY {1000 * v:.3f} {w:.4f}")

    def tick(self):
        if not self.port_ready():
            return
        if self.deadline and time.monotonic() >= self.deadline:
            self.deadline = 0.0
            self.send(STOP)
        data = self.ser.read(4096)
        if not data:
            return
        *lines, self.buffer = (self.buffer + data).split(b"\n")
        if len(self.buffer) > 512:
            self.buffer = b""
        for line in lines:
            try:
                self.telemetry(line.decode("ascii").strip())
            except (UnicodeError, ValueError):
                continue

    def telemetry(self, line):
        self.raw.publish(String(data=line))
        match = TELEMETRY.search(line)
        if not match:
            return
        x, y, yaw, left, right = map(float, match.groups())
        if not all(map(math.isfinite, (x, y, yaw, left, right))):
            return
        self.enabled_at = time.monotonic() if " FW=2 WD=400 EN=1 " in line else 0.0
        if (
            self.enabled_at
            and self.gains_pending
            and not self.deadline
            and left == right == 0
        ):
            self.send(DRIVE_GAINS)
            self.gains_pending = False
        geometry = re.search(r" GEO=([0-9.]+),([0-9.]+),([0-9.]+) ", line)
        if geometry and 185 <= float(geometry[3]) <= 240:
            self.base_mm = float(geometry[3])
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "wheel_odom"
        msg.child_frame_id = "base_footprint"
        p = msg.pose.pose
        p.position.x, p.position.y = x / 1000, y / 1000
        p.orientation.w, p.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
        msg.twist.twist.linear.x = (left + right) / 2000.0
        msg.twist.twist.angular.z = (right - left) / self.base_mm
        for cov in (msg.pose.covariance, msg.twist.covariance):
            for i, var in enumerate((0.0025, 0.0025, 1e6, 1e6, 1e6, 0.01)):
                cov[i * 7] = var
        self.odom.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = RobotDriverNode()
    try:
        rclpy.spin(node)
    finally:
        try:
            node.send(STOP)
        finally:
            node.ser.close()
            node.update_lock.close()
            node.destroy_node()
            rclpy.try_shutdown()
