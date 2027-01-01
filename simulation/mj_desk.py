"""Export an approximate under-desk departure for simulation/test.sh mujoco.

All dimensions are estimates in metres. The origin is the drive axle, +X is
forwards and +Y left. Supply the axle pose on the chosen private map. The
overlay adds solids without erasing any existing map geometry.
"""
import argparse
import json
import math


def desk_scenario(start, *, chair="leg", chair_gap=.06, rug_gap=.025, mark_rug=False):
    """Return world-frame obstacles. Gaps are measured from the chassis sides."""
    if len(start) != 3 or not all(map(math.isfinite, start)):
        raise ValueError("Expected a finite start [x, y, yaw]")
    if not all(math.isfinite(g) and g >= 0 for g in (chair_gap, rug_gap)):
        raise ValueError("Gaps must be finite and nonnegative")
    x0, y0, heading = start
    c, s = math.cos(heading), math.sin(heading)
    obstacles = []

    def add(kind, x, y, width, depth, height, yaw=0.):
        obstacles.append(dict(
            kind=kind, x=x0 + c*x - s*y, y=y0 + s*x + c*y,
            yaw=math.remainder(heading + yaw, math.tau),
            width=width, depth=depth, height=height,
        ))

    half_body = .125
    add("carpet", .32, -(half_body + rug_gap + .3), 1.10, .60, .01)
    # Keep the same inner edge for the lidar-visible tube and a low foot.
    left = half_body + chair_gap
    if chair == "leg":
        add("leg", .30, left + .014, .028, .028, .45)
    elif chair == "tip":
        add("bar", .30, left + .085, .04, .17, .035)
    else:
        raise ValueError("Expected chair 'leg' or 'tip'")

    # Desk supports behind the axle and a dock with the same 90 mm face
    # and 45 degree chamfers as room.py. Leave 5 mm behind the rear panel.
    face = -.216
    add("bar", face - .060, 0., .120, .090, .14)
    for side in (-1, 1):
        add("bar", -.29, side * .42, .06, .06, .70)
        add("bar", face - .0355, side * .0565,
            .024 * math.sqrt(2), .047 * math.sqrt(2), .14, side * math.pi/4)
    scene = dict(start=list(start), obstacles=obstacles)
    if mark_rug:
        # The fresh map starts at the axle with zero yaw. A manual exclusion
        # belongs to that frame, unlike the physical geometry above.
        edge = -(half_body + rug_gap)
        scene["items"] = [dict(kind="zone", name="Ковёр", points=[
            [-.23, edge], [.87, edge], [.87, edge - .60], [-.23, edge - .60],
        ])]
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", nargs=3, type=float, required=True,
                        metavar=("X_M", "Y_M", "YAW_RAD"))
    parser.add_argument("--chair", choices=("leg", "tip"), default="leg")
    parser.add_argument("--chair-gap", type=float, default=.06, help="Left clearance (m)")
    parser.add_argument("--rug-gap", type=float, default=.025, help="Right clearance (m)")
    parser.add_argument("--mark-rug", action="store_true",
                        help="Also draw a manual exclusion in the initial SLAM frame")
    try:
        scene = desk_scenario(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(scene, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
