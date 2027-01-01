"""Batched planar LD19 and chassis geometry for offline Torch/Warp environments.

Inputs are float32 torch tensors on one device. pose[N, 3] holds axle x, y,
yaw in metres and radians, +X forward. boxes[N, K, 5] holds world-space
centre x, y, positive half-extents x, y, and kind (0 for padding).
Scans are synthetic observations. Chassis overlap is private simulator truth.
"""
from functools import lru_cache
import math

import torch
import warp as wp


DISABLED, WALL, BAR, CARPET, MIRROR = range(5)
LIDAR_X = -0.0331  # LD19 position in mj_scene._robot and robot_bringup.motion
CHASSIS_X = -0.086
HALF_SIDE = 0.125


@wp.func
def _cast(boxes: wp.array3d(dtype=float), env: int, ox: float, oy: float,
          dx: float, dy: float, limit: float, skip: int):
    # Slab intersection. A parallel ray inside a slab has no bound on that axis.
    ix = float(0.0)
    iy = float(0.0)
    if wp.abs(dx) > 1.0e-6:
        ix = 1.0 / dx
    if wp.abs(dy) > 1.0e-6:
        iy = 1.0 / dy
    nearest = float(limit)
    mirror = int(-1)
    face_x = bool(False)
    for k in range(boxes.shape[1]):
        kind = int(boxes[env, k, 4])
        if (kind != WALL and kind != MIRROR) or k == skip:
            continue
        x = boxes[env, k, 0] - ox
        y = boxes[env, k, 1] - oy
        hx = boxes[env, k, 2]
        hy = boxes[env, k, 3]
        if (ix == 0.0 and wp.abs(x) > hx) or (iy == 0.0 and wp.abs(y) > hy):
            continue
        rx = hx * wp.abs(ix)
        ry = hy * wp.abs(iy)
        if ix == 0.0:
            rx = 1.0e10
        if iy == 0.0:
            ry = 1.0e10
        tx = x * ix - rx
        ty = y * iy - ry
        enter = wp.max(tx, ty)
        leave = wp.min(x * ix + rx, y * iy + ry)
        if enter >= 0.0 and enter <= leave and enter < nearest:
            nearest = enter
            face_x = tx >= ty
            mirror = -1
            if kind == MIRROR:
                mirror = k
    return nearest, mirror, face_x


@wp.kernel(enable_backward=False)
def _rays(pose: wp.array2d(dtype=float), boxes: wp.array3d(dtype=float),
          limit: float, seed: int, dropout: float, miss: float, reflect: float,
          samples: int, ranges: wp.array2d(dtype=float)):
    env, beam = wp.tid()
    yaw = pose[env, 2]
    ox = pose[env, 0] + LIDAR_X * wp.cos(yaw)
    oy = pose[env, 1] + LIDAR_X * wp.sin(yaw)
    beams = ranges.shape[1]
    rng = wp.rand_init(seed, env * beams + beam)
    best = float(limit)
    for sub in range(samples):
        offset = (float(sub) + 0.5) / float(samples) - 0.5
        a = yaw + ((float(beam) + offset) / float(beams) - 0.5) * 6.28318530718
        dx = wp.cos(a)
        dy = wp.sin(a)
        hit, mirror, face_x = _cast(boxes, env, ox, oy, dx, dy, limit, -1)
        if hit < 0.03 or hit >= best:
            continue
        if dropout > 0.0 and wp.randf(rng) < dropout:
            continue
        if mirror >= 0:
            chance = wp.randf(rng)
            if chance < miss:
                continue
            if chance < miss + reflect:
                # One specular bounce. No return from a second mirror.
                px = ox + hit * dx
                py = oy + hit * dy
                if face_x:
                    dx = -dx
                else:
                    dy = -dy
                second, other, _ = _cast(boxes, env, px, py, dx, dy, limit - hit, mirror)
                if other >= 0 or second >= limit - hit:
                    continue
                hit = hit + second
        best = wp.min(best, hit)
    ranges[env, beam] = best


@wp.kernel(enable_backward=False)
def _overlap(pose: wp.array2d(dtype=float), boxes: wp.array3d(dtype=float),
             margin: float, result: wp.array2d(dtype=wp.bool)):
    env, k = wp.tid()
    c = wp.cos(pose[env, 2])
    s = wp.sin(pose[env, 2])
    x = boxes[env, k, 0] - (pose[env, 0] + CHASSIS_X * c)
    y = boxes[env, k, 1] - (pose[env, 1] + CHASSIS_X * s)
    hx = boxes[env, k, 2]
    hy = boxes[env, k, 3]
    side = HALF_SIDE + margin
    abs_c = wp.abs(c)
    abs_s = wp.abs(s)
    extent = side * (abs_c + abs_s)
    # Separating-axis test on the two world axes and both chassis axes.
    result[env, k] = (boxes[env, k, 4] != 0.0
                      and wp.abs(x) <= extent + hx and wp.abs(y) <= extent + hy
                      and wp.abs(c * x + s * y) <= side + hx * abs_c + hy * abs_s
                      and wp.abs(c * y - s * x) <= side + hx * abs_s + hy * abs_c)


@lru_cache(maxsize=32)
def _stream(torch_stream):
    return wp.stream_from_torch(torch_stream)


def _launch(kernel, pose, boxes, params, out):
    if (pose.ndim != 2 or pose.shape[1] != 3 or boxes.ndim != 3
            or boxes.shape[0] != pose.shape[0] or boxes.shape[2] != 5):
        raise ValueError("Expected axle poses [N,3] and boxes [N,K,5]")
    if pose.device != boxes.device or pose.dtype != torch.float32 or boxes.dtype != torch.float32:
        raise ValueError("Poses and boxes must be float32 tensors on the same device")
    if out.numel():
        wp.init()
        stream = _stream(torch.cuda.current_stream(pose.device)) if pose.is_cuda else None
        # Alias Torch storage on its current stream, without CPU copies or barriers.
        args = [wp.from_torch(t, requires_grad=False, return_ctype=True)
                for t in (pose, boxes, out)]
        wp.launch(kernel, dim=tuple(out.shape), inputs=[args[0], args[1], *params],
                  outputs=[args[2]], device=wp.device_from_torch(pose.device),
                  stream=stream, record_tape=False)
    return out


def scan(pose, boxes, beams=96, max_range=6., seed=0, step=0, dropout=0.,
         mirror_dropout=.5, mirror_reflect=.45, subrays=1):
    """Metres [N, beams] from -pi inclusive to pi exclusive. Missing = max_range.

    Low bars and carpet lie below the laser. Mirrors can drop, reflect or
    return beams directly. subrays > 1 min-pools a centred angular sector.
    Change step every sweep for reproducible time-varying sensor noise.
    """
    if not (isinstance(beams, int) and beams > 0 and isinstance(subrays, int) and subrays > 0
            and math.isfinite(max_range) and max_range > .03):
        raise ValueError("Expected positive beam counts and a finite range > 3 cm")
    if not (0 <= dropout <= 1 and 0 <= mirror_dropout <= 1
            and 0 <= mirror_reflect and mirror_dropout + mirror_reflect <= 1):
        raise ValueError("Invalid dropout or reflection probability")
    key = (seed + step * 2654435761) & 0x7fffffff
    params = [float(max_range), key, float(dropout), float(mirror_dropout),
              float(mirror_reflect), subrays]
    out = pose.new_empty((pose.shape[0], beams))
    return _launch(_rays, pose, boxes, params, out)


def contacts(pose, boxes, margin=0.):
    """Boolean [N,K] overlap, including low obstacles. Margin pads each chassis side."""
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Expected a finite nonnegative chassis margin")
    out = torch.empty(boxes.shape[:2], dtype=torch.bool, device=pose.device)
    return _launch(_overlap, pose, boxes, [float(margin)], out)
