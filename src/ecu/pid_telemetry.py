"""Read-only ROS bridge for the wheel chart, executed inside the ROS container."""

import math
import re
import time

TRACK = re.compile(r"\bGEO=[\d.]+,[\d.]+,([\d.]+)\b")


class WheelReference:
    """Pair ESP32 feedback with the latest post-limiter command at the Jetson."""

    def __init__(self):
        self.velocity = (0.0, 0.0)
        self.until = 0.0

    def command(self, now, linear, angular, age):
        # Match robot_driver's units, timestamp guard and UART precision.
        self.until = 0.0
        if not (-0.02 <= age < 0.18 and abs(angular) <= 1.6 and math.isfinite(linear)):
            return
        self.velocity = float(f"{linear * 1000:.3f}"), float(f"{angular:.4f}")
        self.until = now + 0.2

    def sample(self, line, now):
        if "SPD L=" not in line or "REF L=" in line:
            return line
        track = TRACK.search(line)
        if not track or not 185 <= float(track[1]) <= 240:
            return line
        v, omega = self.velocity
        half = float(track[1]) / 2
        # The driver sends STOP on watchdog expiry. The ESP32 also drops
        # very small commands to zero before evaluating the wheel PID.
        if (
            now >= self.until
            or " EN=1 " not in line
            or (abs(v) < 10 and abs(omega) < 0.1)
            or abs(v) + abs(omega) * half > 500.1
        ):
            v = omega = 0.0
        return f"{line} REF L={v - omega * half:.2f} R={v + omega * half:.2f}"


def main():
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node("ecu_web_raw_reader")
    reference = WheelReference()

    def command(msg):
        stamp = msg.header.stamp
        age = (node.get_clock().now().nanoseconds - stamp.sec * 10**9 - stamp.nanosec) * 1e-9
        reference.command(time.monotonic(), msg.twist.linear.x, msg.twist.angular.z, age)

    def feedback(msg):
        print(reference.sample(msg.data, time.monotonic()), flush=True)

    node.create_subscription(TwistStamped, "/drive/validated", command, 1)
    node.create_subscription(String, "/ESP32_RAW", feedback, 50)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
