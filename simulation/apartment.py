"""Planar differential drive and a ray-cast LD19 in a private ROS map snapshot."""
import ctypes as ct
import json
import os
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import yaml

from robot_bringup.floor import Floor
from robot_bringup.motion import LIDAR_X


class Apartment:
    def __init__(self, path, start=None):
        path = Path(path)
        spec = yaml.safe_load(path.read_text())
        if spec.get("negate") or spec["origin"][2] or spec.get("mode") != "trinary":
            raise ValueError("Expected unrotated Turtlebot trinary map")
        image = np.asarray(Image.open(path.parent / spec["image"]))[::-1]
        occupancy = 1 - image / 255.
        grid = np.where(occupancy < spec["free_thresh"], 0,
                        np.where(occupancy > spec["occupied_thresh"], 100, -1))
        self.floor = f = Floor(grid, spec["resolution"], spec["origin"][:2], [])
        labels, _ = ndimage.label(f.clearance > .2)
        if not labels.any():
            raise ValueError("No accessible floor")
        self.access = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
        self.hint = None
        marker = path.with_name("dock-marker.json")
        if marker.exists():
            self.hint = json.loads(marker.read_text())["point"]
        if start is None:
            rows, cols = np.where(self.access & (f.clearance >= .36))
            if not len(rows):
                raise ValueError("No safe start. Supply an explicit pose.")
            dx, dy = f.cell(self.hint or [0., 0.])
            i = np.argmin(np.hypot(cols - dx, rows - dy))
            start = f.world(cols[i], rows[i]) + [0.]
        self.pose = tuple(start)
        self.fast = None
        if os.environ.get("TB_RAYS"):
            self.fast = ct.CDLL(os.environ["TB_RAYS"]).scan
            self.fast.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
                                  *([ct.c_double] * 4), ct.c_void_p, ct.c_int]
            self.fast.restype = None
        self.wheels = np.zeros(2)
        self.contacts = 0
        self.travel = 0.
        self.trace = [self.pose]
        f.free = np.ascontiguousarray(f.free)
        self.seen = np.zeros_like(f.free)
        if self.collision(self.pose):
            raise ValueError("The initial footprint intersects the map boundary or an obstacle")
        self.angles = np.linspace(-math.pi, math.pi, 455)
        self.ray = np.arange(.03, 10., f.r * .45)
        # Unknown areas bound the simulation. Never present them as explored floor.
        self.occupied = np.pad(~f.free, 1, constant_values=True)

    def collision(self, pose):
        # SAT rectangle vs grid cells. Model physical dimensions, not Nav2 inflation.
        f = self.floor
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        x -= .0865 * c
        y -= .0865 * s
        ex, ey = .1345 * abs(c) + .125 * abs(s), .1345 * abs(s) + .125 * abs(c)
        i, j = f.cell([x - ex, y - ey])
        u, v = f.cell([x + ex, y + ey])
        if i < 0 or j < 0 or u >= f.w or v >= f.h:
            return True
        rows, cols = np.where(~f.free[j:v+1, i:u+1])
        if not len(cols):
            return False
        dx = f.origin[0] + (cols + i + .5) * f.r - x
        dy = f.origin[1] + (rows + j + .5) * f.r - y
        pad = .5 * f.r * (abs(c) + abs(s))
        return bool(np.any((abs(dx*c + dy*s) <= .1345 + pad)
                           & (abs(dy*c - dx*s) <= .125 + pad)))

    def advance(self, v, w, dt=.05):
        # Integrate wheel travel in small increments, including the rear corner sweep.
        half = .21294 / 2
        self.wheels = np.clip([v - w*half, v + w*half], -.5, .5)
        v, w = float(self.wheels.mean()), float(np.diff(self.wheels)[0] / (2 * half))
        if not (v or w):
            return 0., 0.
        count = max(1, math.ceil((abs(v) + .26 * abs(w))*dt/.009))
        for _ in range(count):
            x, y, a = self.pose
            da = w * dt / count
            ds = v * dt / count
            p = (x + ds*math.cos(a + da/2), y + ds*math.sin(a + da/2), a + da)
            if self.collision(p):
                self.contacts += 1
                self.wheels[:] = 0
                return 0., 0.
            self.travel += abs(ds)
            self.pose = p
        self.trace.append(self.pose)
        return v, w

    def scan(self):
        f = self.floor
        x, y, a = self.pose
        x += LIDAR_X * math.cos(a) - f.origin[0]
        y += LIDAR_X * math.sin(a) - f.origin[1]
        if self.fast:
            out = np.empty(len(self.angles))
            self.fast(f.free.ctypes.data, self.seen.ctypes.data, f.w, f.h,
                      f.r, x, y, a, out.ctypes.data, len(out))
            return out
        # Sample only out to the furthest possible map edge.
        t = self.ray[:int(math.hypot(f.w, f.h) / .45) + 2]
        theta = a + self.angles[:, None]
        ix = np.floor((x + np.cos(theta) * t) / f.r).astype(np.int32)
        iy = np.floor((y + np.sin(theta) * t) / f.r).astype(np.int32)
        np.clip(ix, -1, f.w, out=ix)
        np.clip(iy, -1, f.h, out=iy)
        hits = self.occupied[iy + 1, ix + 1]
        first = np.where(hits.any(axis=1), hits.argmax(axis=1), len(t))
        visible = np.arange(len(t))[None, :] < first[:, None]
        self.seen[iy[visible], ix[visible]] = True
        return np.append(t, np.inf)[first]

    def metrics(self):
        return dict(metres=round(self.travel, 3), contacts=self.contacts,
                    coverage=round(float(self.seen[self.access].mean()), 4),
                    pose=self.pose)
