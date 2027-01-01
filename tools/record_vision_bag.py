"""Passive, bounded ROS 2 bag capture. Run inside the robot's ROS container.

python3 record_vision_bag.py /data/bags/vision-01 --seconds 300
Stop early with Ctrl+C or by creating /data/bags/vision-01.stop.
The receive time of each original JPEG is NOT the time of exposure.
No microphone, annotated images, outgoing commands or ROS publishers.
"""
import argparse
import os
from pathlib import Path
import queue
import shutil
import threading
import time
import urllib.request
from collections import Counter

import rclpy
import rosbag2_py as bag
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, LaserScan


CAMERA = "/camera/image_raw/compressed"
SCAN = "/ldlidar_node/scan"
URL = "http://127.0.0.1:1984/api/stream.mjpeg?src=webcam"


def frames(stop, pending):
    with urllib.request.urlopen(URL, timeout=5) as stream:
        buf = bytearray()
        while not stop.is_set():
            chunk = stream.read1(65536)
            if not chunk:
                raise EOFError("Camera disconnected")
            buf.extend(chunk)
            while True:
                start = buf.find(b"\xff\xd8")
                end = buf.find(b"\xff\xd9", start + 2)
                if start < 0 or end < 0:
                    if len(buf) > 2_000_000:
                        raise ValueError("Invalid MJPEG frame")
                    break
                pending.put_nowait((time.time_ns(), bytes(buf[start:end + 2])))
                del buf[:end + 2]


def record(path, seconds):
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True)
    flag = Path(str(path) + ".stop")
    if path.exists() or flag.exists():
        raise FileExistsError(path)
    if shutil.disk_usage(path.parent).free < 2 * 1024**3:
        raise RuntimeError("Less than 2 GiB available")
    rclpy.init(args=[])
    node = Node("vision_recorder", enable_rosout=False, start_parameter_services=False)
    writer = bag.SequentialWriter()
    counts = Counter()
    pending = queue.Queue(8)
    stop = threading.Event()
    writer.open(bag.StorageOptions(uri=str(path), storage_id="sqlite3"),
                bag.ConverterOptions("cdr", "cdr"))

    def store(name, msg, stamp=None):
        writer.write(name, serialize_message(msg), stamp or time.time_ns())
        counts[name] += 1

    try:
        topics = {CAMERA: CompressedImage, SCAN: LaserScan, "/wheel/odom": Odometry,
                  "/odom": Odometry, "/drive/validated": TwistStamped}
        for index, (name, cls) in enumerate(topics.items(), 1):
            # A replay must not feed velocity commands back to the driver.
            dest = "/recorded" + name if name.startswith("/drive/") else name
            kind = cls.__module__.split(".")[0] + "/msg/" + cls.__name__
            fields = dict(name=dest, type=kind, serialization_format="cdr")
            try:
                meta = bag.TopicMetadata(**fields)  # Humble
            except TypeError:
                meta = bag.TopicMetadata(id=index, **fields)  # Jazzy
            writer.create_topic(meta)
            if name != CAMERA:
                node.create_subscription(cls, name, lambda m, d=dest: store(d, m),
                                         qos_profile_sensor_data)
        thread = threading.Thread(target=frames, args=(stop, pending), daemon=True)
        thread.start()
        start = last_report = last_image = time.monotonic()
        ready = False
        while rclpy.ok() and time.monotonic() - start < seconds and not flag.exists():
            rclpy.spin_once(node, timeout_sec=.05)
            now = time.monotonic()
            while not pending.empty():
                stamp, jpeg = pending.get_nowait()
                msg = CompressedImage()
                msg.header.frame_id = "camera_optical_frame"
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
                msg.format, msg.data = "jpeg", jpeg
                store(CAMERA, msg, stamp)
                last_image = now
            if not thread.is_alive() or now - last_image > 8:
                raise RuntimeError("No camera stream")
            if not ready and min(counts[k] for k in (CAMERA, SCAN, "/odom", "/wheel/odom")) >= 2:
                ready = True
                print("READY", dict(counts), flush=True)
            if not ready and now - start > 15:
                raise RuntimeError("Missing sensors")
            if now - last_report >= 5:
                print(round(now - start), dict(counts), flush=True)
                if shutil.disk_usage(path.parent).free < 1024**3:
                    raise RuntimeError("Low disk space")
                last_report = now
    finally:
        stop.set()
        if hasattr(writer, "close"):
            writer.close()
        del writer
        node.destroy_node()
        rclpy.try_shutdown()
        print("Closed", path, dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=300)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 900:
        parser.error("Choose 1 to 900 seconds")
    record(args.output, args.seconds)
