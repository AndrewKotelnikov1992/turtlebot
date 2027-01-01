"""Sole ROS owner of odom -> base_footprint. Never synthesize a wheel heartbeat."""

import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from .fusion import Fusion
from .motion import project


def seconds(msg):
    stamp = msg.header.stamp
    return stamp.sec + stamp.nanosec * 1e-9


class OdometryNode(Node):
    def __init__(self):
        super().__init__("local_odometry")
        self.estimator = Fusion()
        self.pending = None
        self.tf = TransformBroadcaster(self)
        self.out = self.create_publisher(Odometry, "/odom", 5)
        self.status = self.create_publisher(String, "/odom/source", 1)
        self.create_subscription(Odometry, "/wheel/odom", self.wheel, 5)
        self.create_subscription(
            LaserScan, "/ldlidar_node/scan", self.scan, qos_profile_sensor_data
        )

    def scan(self, msg):
        # LD19 stamps the completed revolution at publication. Approximate
        # its midpoint. Instantaneous simulated scans have scan_time == 0.
        t = seconds(msg) - min(0.09, max(0.0, msg.scan_time / 2))
        if self.pending is None or t > self.pending[0]:
            self.pending = t, msg

    def wheel(self, msg):
        t = seconds(msg)
        age = self.get_clock().now().nanoseconds * 1e-9 - t
        f = self.estimator
        if not -0.02 <= age < 0.25 or (f.history and t <= f.history[-1][0]):
            return
        pose = msg.pose.pose
        q = pose.orientation
        raw = pose.position.x, pose.position.y, 2 * math.atan2(q.z, q.w)
        if not all(map(math.isfinite, raw)):
            return
        f.wheel(t, raw)
        evidence = None
        if self.pending and self.pending[0] <= t:
            stamp, laser = self.pending
            self.pending = None
            evidence = f.scan(stamp, project(laser.ranges, laser.angle_min, laser.angle_increment))
        x, y, a = f.pose
        msg.header.frame_id = "odom"
        pose.position.x, pose.position.y = float(x), float(y)
        q.z, q.w = math.sin(a / 2), math.cos(a / 2)
        # Keep instantaneous encoder twist for the motor-stop interlock.
        # Fused pose, never wheel travel, measures progress and retreat.
        self.out.publish(msg)
        tf = TransformStamped()
        tf.header, tf.child_frame_id = msg.header, msg.child_frame_id
        tf.transform.translation.x, tf.transform.translation.y = float(x), float(y)
        tf.transform.rotation = q
        self.tf.sendTransform(tf)
        self.status.publish(String(data="slip" if f.slipping else f.source))
        if evidence:
            self.get_logger().warning(
                f"{evidence} scan_time_ms={1000 * laser.scan_time:.0f} wheel_age_ms={1000 * age:.0f}"
            )


def main(args=None):
    rclpy.init(args=args)
    node = OdometryNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
