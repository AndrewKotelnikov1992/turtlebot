"""Read-only, on-demand access to the rolling Nav2 grid for the map overlay."""

import base64
import json
import math
import os
import socket
import time
from pathlib import Path


def snapshot(grid):
    m = grid.metadata
    origin = m.origin
    q = origin.orientation
    w, h = m.size_x, m.size_y
    if (
        grid.header.frame_id != "odom"
        or not (0 < w <= 256 and 0 < h <= 256 and 0 < m.resolution <= 1)
        or len(grid.data) != w * h
    ):
        raise ValueError("Invalid local costmap")
    return {
        "w": w,
        "h": h,
        "r": m.resolution,
        "origin": [origin.position.x, origin.position.y,
                   math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.z**2 + q.y**2))],
        "cells": base64.b64encode(bytes(grid.data)).decode("ascii"),
    }


class CostmapBridge:
    """Keep costmap clients off the motion command socket and never wait in a callback."""

    def __init__(self, node, directory):
        from nav2_msgs.srv import GetCostmap

        self.client = node.create_client(GetCostmap, "/local_costmap/get_costmap")
        self.request = GetCostmap.Request()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        endpoint = directory / "costmap.sock"
        endpoint.unlink(missing_ok=True)
        self.sock.bind(str(endpoint))
        self.future = None
        self.peers = set()
        self.timer = node.create_timer(0.1, self.poll)

    def send(self, data):
        for peer in self.peers:
            try:
                self.sock.sendto(data, peer)
            except OSError:
                pass  # The browser may have cancelled its request.
        self.peers.clear()

    def poll(self):
        for _ in range(8):
            try:
                request, peer = self.sock.recvfrom(1024)
            except BlockingIOError:
                break
            if peer and request == b"costmap":
                self.peers.add(peer)
        if not self.peers:
            return
        try:
            if self.future is None:
                if not self.client.service_is_ready():
                    return self.send(b"")
                self.deadline = time.monotonic() + 0.75
                self.future = self.client.call_async(self.request)
            if time.monotonic() > self.deadline:
                self.future.cancel()
                self.future = None
                return self.send(b"")
            if self.future.done():
                future, self.future = self.future, None
                self.send(json.dumps(snapshot(future.result().map), allow_nan=False).encode())
        except Exception:
            self.future = None
            self.send(b"")


if __name__ == "__main__":
    # Also usable alongside a running mapping session without restarting SLAM.
    import rclpy

    rclpy.init()
    node = rclpy.create_node("local_costmap_view")
    bridge = CostmapBridge(node, Path(os.environ.get("TB_DATA", "/data")))
    rclpy.spin(node)
