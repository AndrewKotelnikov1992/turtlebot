"""Generate differential-drive Smac primitives on the actual SLAM grid."""

import math


def primitives(resolution=0.04, radius=0.30):
    # Integer bearings give exact cell centres even on the short diagonals.
    vectors = [(1, 0), (2, 1), (1, 1), (1, 2)]
    for _ in range(3):
        vectors.extend([(-y, x) for x, y in vectors[-4:]])
    angles = [math.atan2(y, x) % math.tau for x, y in vectors]
    paths = []

    def add(i, j, poses, length=0., arc=0., left=True):
        paths.append(dict(
            trajectory_id=len(paths), start_angle_index=i, end_angle_index=j,
            trajectory_radius=radius if arc else 0., trajectory_length=length,
            arc_length=arc, straight_length=length - arc, left_turn=left,
            poses=poses,
        ))

    for i, (x, y) in enumerate(vectors):
        a = angles[i]
        step = resolution * math.hypot(x, y)
        add(i, i, [[x * resolution, y * resolution, a]], step)
        for direction in (-1, 1):
            j = (i + direction) % len(angles)
            b = angles[j]
            delta = math.remainder(b - a, math.tau)
            add(i, j, [[0., 0., b]], left=direction > 0)
            # Round the corner between two grid-aligned segments. The circle
            # touches both headings at the same distance from their intersection.
            trim = radius * math.tan(abs(delta) / 2)
            step2 = resolution * math.hypot(*vectors[j])
            pre = math.ceil(trim / step) * step - trim
            post = math.ceil(trim / step2) * step2 - trim
            arc = abs(delta) * radius
            length = pre + arc + post
            poses = []
            n = math.ceil(length / resolution)
            for k in range(1, n + 1):
                d = k * length / n
                theta = a + direction * min(arc, max(0., d - pre)) / radius
                tail = max(0., d - pre - arc)
                px = min(d, pre) * math.cos(a) + tail * math.cos(b)
                py = min(d, pre) * math.sin(a) + tail * math.sin(b)
                px += direction * radius * (math.sin(theta) - math.sin(a))
                py += direction * radius * (math.cos(a) - math.cos(theta))
                # Avoid rounding 2π up to bin 72 in Humble's collision checker.
                poses.append([round(px, 8), round(py, 8), b if k == n else theta % math.tau])
            add(i, j, poses, length, arc, direction > 0)
    return dict(lattice_metadata=dict(
        turning_radius=radius, grid_resolution=resolution, motion_model="diff",
        num_of_headings=len(angles), heading_angles=angles, number_of_trajectories=len(paths)
    ), primitives=paths)
