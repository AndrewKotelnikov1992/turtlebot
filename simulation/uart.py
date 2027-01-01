"""Use only a private pseudo-terminal and a separate domain with no network."""

import fcntl
import os
import pty
import select
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from robot_driver.robot_driver_node import DRIVE_GAINS, STOP, RobotDriverNode

if os.path.exists("/dev/ttyTHS2") or os.getenv("ROS_DOMAIN_ID") != "98":
    raise RuntimeError("Run in the isolated UART test container")

master, slave = pty.openpty()
port = os.ttyname(slave)
assert port.startswith("/dev/pts/")
rclpy.init(args=["--ros-args", "-p", "port:=" + port])
driver = RobotDriverNode()
assert driver.ser.port == port


def read():
    assert select.select([master], [], [], 1)[0], "UART timed out"
    return os.read(master, 4096).decode().strip()


def frame(version):
    extra = "FW=2 WD=400 EN=1 GEO=68.000,68.000,212.940 " if version == 2 else ""
    payload = (
        "POS X=0.00 Y=0.00 Th=0.00 "
        + extra
        + "ENC L=0 R=0 SPD L=0.00 mm/s R=0.00 mm/s PWR V=16.500 I=-0.711 A\r\n"
    )
    os.write(master, payload.encode())
    time.sleep(0.02)
    driver.tick()


def drive(age=0, v=0.1, w=0.0):
    msg = TwistStamped()
    stamp = driver.get_clock().now() - rclpy.duration.Duration(seconds=age)
    msg.header.stamp = stamp.to_msg()
    msg.twist.linear.x = v
    msg.twist.angular.z = w
    driver.drive(msg)
    return read()


assert read() == STOP
frame(1)
assert drive() == STOP
frame(2)
assert read() == DRIVE_GAINS
assert drive(0.3) == STOP
assert drive(v=0.5) == "SET_ROBOT_VELOCITY 500.000 0.0000"
assert drive(v=0.0, w=-1.6) == "SET_ROBOT_VELOCITY 0.000 -1.6000"
assert drive(v=0.5, w=0.1) == STOP
assert drive(v=0.0, w=1.61) == STOP
assert drive(v=0.501) == STOP
assert drive() == "SET_ROBOT_VELOCITY 100.000 0.0000"
time.sleep(0.24)
driver.tick()
assert read() == STOP
time.sleep(0.15)
assert drive() == STOP
with open("/tmp/mcu.lock", "a") as updater:
    fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
    driver.tick()
    assert not driver.ser.is_open and read() == STOP
    driver.tick()
    assert not driver.ser.is_open
driver.tick()
assert driver.ser.is_open and read() == STOP
assert drive() == STOP
driver.ser.close()
driver.destroy_node()
rclpy.shutdown()
print(
    "Virtual UART passed: legacy firmware, stale commands, v2 drive, command timeout and telemetry timeout"
)
