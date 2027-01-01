"""Headless MuJoCo dynamics and LD19 for a Turtlebot apartment snapshot.

All coordinates are in metres, with angles in radians. The pose is the floor
projection of the drive axle, X towards the camera. Pose and contact reports
are for evaluation only. The controller gets wheel travel and range scans.
"""

import math

import mujoco as mj
import numpy as np


RADIUS = .034
TRACK = .21294
TICKS = 330
STEP = .0025
BEAMS = 455
SCAN_PERIOD = .1
MAX_RANGE = 10.
# Nominal URDF optical centre relative to the axle projection. The lens
# angle is an estimate until the real webcam is calibrated.
CAMERA_X = .039
CAMERA_Z = .04363
CAMERA_FOVY = 54.


def front_camera_xml(parent_z=0.):
    # MuJoCo looks down local -Z. Image right is robot -Y, up is +Z.
    return (f'<camera name="front" pos="{CAMERA_X} 0 {CAMERA_Z-parent_z}" '
            f'xyaxes="0 -1 0 0 0 1" fovy="{CAMERA_FOVY}"/>')


# MuJoCo 3.5 added a positional normal buffer between dist and nray.
_NORMAL_ARG = (None,) if tuple(map(int, mj.__version__.split(".")[:2])) >= (3, 5) else ()


def _runs(mask):
    """Cover True cells exactly, combining identical spans in consecutive rows."""
    starts = {}
    for y, row in enumerate(np.pad(mask, ((0, 1), (1, 1)))):
        spans = np.flatnonzero(row[:-1] != row[1:]).reshape(-1, 2)
        following = {}
        for x0, x1 in spans:
            following[x0, x1] = starts.pop((x0, x1), y)
        for (x0, x1), y0 in starts.items():
            yield x0, y0, x1, y
        starts = following


def _walls(floor):
    # A border also closes maps whose outermost cells are known free.
    mask = np.pad(~floor.free, 1, constant_values=True)
    rows = list(_runs(mask))
    cols = [(y0, x0, y1, x1) for x0, y0, x1, y1 in _runs(mask.T)]
    r = floor.r
    for x0, y0, x1, y1 in min((rows, cols), key=len):
        x = floor.origin[0] + r * ((x0 + x1) / 2 - 1)
        y = floor.origin[1] + r * ((y0 + y1) / 2 - 1)
        yield x, y, (x1 - x0) * r / 2, (y1 - y0) * r / 2


def _positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive size or friction coefficient")
    return value


def _carpet(name, rx, ry, height):
    # A shallow edge lets the chassis ride up rather than treating pile as a
    # vertical curb. A narrow or oblique ridge can unload one or both tyres.
    bevel = min(2.5 * height, .5 * rx, .5 * ry)
    vertices = " ".join(
        f"{sx * (rx - inset)} {sy * (ry - inset)} {z}"
        for inset, z in ((0, 0), (bevel, height))
        for sx in (-1, 1) for sy in (-1, 1)
    )
    return f'<mesh name="{name}" vertex="{vertices}"/>'


def _world(floor, obstacles):
    geoms, kinds, patches, assets, mirrors = [], [None], [], [], {}
    for x, y, rx, ry in _walls(floor):
        geoms.append(f'<geom type="box" pos="{x} {y} .6" size="{rx} {ry} .6"/>')
        kinds.append("wall")
    for obj in obstacles:
        kind = obj["kind"]
        if kind not in ("bar", "leg", "mirror", "carpet", "slippery"):
            raise ValueError(f"Unknown obstacle: {kind}")
        x, y, yaw = float(obj["x"]), float(obj["y"]), float(obj.get("yaw", 0))
        if not all(map(math.isfinite, (x, y, yaw))):
            raise ValueError("Non-finite obstacle pose")
        rx = _positive(obj["width"]) / 2
        ry = _positive(obj["depth"]) / 2 if kind != "leg" else rx
        if kind in ("slippery", "carpet"):
            patches.append((x, y, math.cos(yaw), math.sin(yaw), rx, ry,
                            _positive(obj.get("grip", .02 if kind == "slippery" else .45))))
        if kind == "slippery":
            # A material patch on the ground, not a second contact plane.
            geoms.append('<geom type="box" group="2" contype="0" conaffinity="0" '
                         f'pos="{x} {y} 0" euler="0 0 {yaw}" size="{rx} {ry} .0001" '
                         'rgba=".18 .55 .8 .6"/>')
            kinds.append(None)
            continue
        if kind == "mirror":
            dropout = float(obj.get("dropout", .85))
            reflect = float(obj.get("reflect", 0.))
            if not (0 <= dropout <= 1 and 0 <= reflect <= 1 and dropout + reflect <= 1):
                raise ValueError("Mirror dropout and reflect must sum to at most 1")
            seed = int(obj.get("seed", 0))
            if seed < 0:
                raise ValueError("Mirror seed must be nonnegative")
            mirrors[len(kinds)] = (dropout, reflect, seed)
        height = _positive(obj.get("height", {
            "bar": .035, "leg": .4, "mirror": 2., "carpet": .01,
        }[kind]))
        if kind == "carpet":
            name = f"carpet{len(kinds)}"
            assets.append(_carpet(name, rx, ry, height))
            geoms.append(f'<geom type="mesh" mesh="{name}" pos="{x} {y} 0" '
                         f'euler="0 0 {yaw}" rgba=".58 .37 .24 1"/>')
            kinds.append(kind)
            continue
        rz = height / 2
        shape = (f'type="cylinder" size="{rx} {rz}"' if kind == "leg" else
                 f'type="box" size="{rx} {ry} {rz}"')
        geoms.append(f'<geom {shape} pos="{x} {y} {rz}" euler="0 0 {yaw}" '
                     'rgba=".84 .46 .19 1"/>')
        kinds.append(kind)
    return "".join(assets), "".join(geoms), kinds, patches, mirrors


# Positions and dimensions from turtlebot.urdf.xacro. Masses, torque limit,
# servo gain and rolling resistance are estimates, not measured motor data.
# The two rear ball supports are approximated as low-friction spherical skids.
def _robot(grip, *, camera=False):
    wheels, drives = [], []
    for side, sign in (("left", 1), ("right", -1)):
        wheels.append(f"""
          <geom type="sphere" pos="-.18725 {sign * .10125} -.028" size=".006"
                mass=".002" priority="1" friction=".008 0 0"/>
          <body name="{side}" pos="0 {sign * TRACK / 2} 0">
            <joint name="{side}" type="hinge" axis="0 1 0" armature=".0005"/>
            <geom name="{side}" type="cylinder" euler="{math.pi/2} 0 0"
                  size="{RADIUS} .0135" mass=".08" priority="1"
                  friction="{grip} 0 0" rgba=".11 .12 .15 1"/>
          </body>""")
        drives.append(f'<velocity joint="{side}" kv=".2" forcerange="-.15 .15"/>')
    body = f"""
        <body name="base" pos="0 0 {RADIUS}" childclass="robot">
          <freejoint/>
          {front_camera_xml(RADIUS) if camera else ''}
          <geom name="chassis" type="box" pos="-.086 0 .010" size=".125 .125 .0355" mass="2.4"
                rgba=".85 .88 .9 1"/>
          <geom type="cylinder" pos="-.0331 0 .03644" size=".02 .015" mass=".05"
                rgba=".14 .16 .2 1"/>
          <site name="ld19" pos="-.0331 0 .04889" size=".002"/>
          {''.join(wheels)}
        </body>"""
    return body, "".join(drives)


class Physics:
    """Reusable CPU world. Call reset before the first command of each trial.

    Obstacles specify centre x/y, width along local X, depth along local Y,
    yaw and height. A leg uses width as diameter. Slippery patches and raised
    carpets accept tyre grip. Mirrors are solid. For each incoming ray the
    probabilities of a miss, one specular reflection or a direct return are
    dropout, reflect and 1-dropout-reflect. Reset restarts each mirror's seed.
    """

    def __init__(self, floor, obstacles=(), grip=.8):
        self.floor = floor
        self.grip = _positive(grip)
        assets, geoms, self._kind, self._patches, self._mirrors = _world(floor, obstacles)
        robot, drives = _robot(self.grip, camera=True)
        self.model = mj.MjModel.from_xml_string(f"""
          <mujoco model="Turtlebot">
            <compiler angle="radian" autolimits="true"/>
            <visual><map znear=".0005"/><quality offsamples="0"/></visual>
            <option timestep="{STEP}" integrator="implicitfast" cone="elliptic"
                    impratio="5" iterations="25"/>
            <default>
              <geom solref=".008 1" solimp=".95 .99 .001" contype="1" conaffinity="2"/>
              <default class="robot">
                <geom group="1" contype="2" conaffinity="1"/>
              </default>
            </default>
            <asset>{assets}</asset>
            <worldbody>
              <geom type="plane" size="0 0 .1" rgba=".42 .46 .48 1"/>
              {geoms}
              {robot}
            </worldbody>
            <actuator>{drives}</actuator>
          </mujoco>""")
        self.data = mj.MjData(self.model)
        self._tyres = [self.model.geom(s).id for s in ("left", "right")]
        self._chassis = self.model.geom("chassis").id
        self._lidar = self.model.site("ld19").id
        angles = np.linspace(-math.pi, math.pi, BEAMS)
        self._rays = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(BEAMS)))
        self._groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        self._ids = np.empty(BEAMS, np.int32)
        self.wheels = np.zeros(2)
        self.raw_ranges = np.empty(BEAMS)
        self.mirror_hits = np.empty(BEAMS, dtype=bool)
        self._clear_stats()

    def _clear_stats(self):
        self.wheels.fill(0.)
        self.contacts = 0
        self.contact_kind = self.last_contact_kind = None
        self._last_hit = -math.inf
        self.raw_ranges.fill(np.inf)
        self.mirror_hits.fill(False)
        self._noise = {idx: np.random.default_rng(seed)
                       for idx, (_, _, seed) in self._mirrors.items()}

    @property
    def pose(self):
        q = self.data.qpos
        w, x, y, z = q[3:7]
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        return float(q[0]), float(q[1]), yaw

    def _contact(self):
        # World geoms precede the robot and only robot/world pairs can collide.
        for a, b in self.data.contact.geom:
            kind = self._kind[min(a, b)]
            if kind == "carpet" and max(a, b) != self._chassis:
                continue  # rolling over pile alone is not a chassis collision
            if kind:
                return kind
        return None

    def _traction(self):
        for idx in self._tyres:
            x, y = self.data.geom_xpos[idx, :2]
            grip = self.grip
            for px, py, c, s, rx, ry, mu in self._patches:
                dx, dy = x-px, y-py
                if abs(c*dx+s*dy) <= rx and abs(c*dy-s*dx) <= ry:
                    grip = min(grip, mu)
            self.model.geom_friction[idx, 0] = grip

    def reset(self, pose):
        x, y, yaw = map(float, pose)
        if not all(map(math.isfinite, (x, y, yaw))):
            raise ValueError("Non-finite start pose")
        i, j = self.floor.cell((x, y))
        if not (0 <= i < self.floor.w and 0 <= j < self.floor.h and self.floor.free[j, i]):
            raise ValueError("Start outside the free floor")
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:7] = x, y, RADIUS, math.cos(yaw/2), 0, 0, math.sin(yaw/2)
        mj.mj_forward(m, d)
        if any(self._kind[min(a, b)] for a, b in d.contact.geom):
            raise ValueError("Start intersects an obstacle")
        self._traction()
        mj.mj_step(m, d, nstep=60)
        mj.mj_forward(m, d)
        d.time = 0.
        self._clear_stats()

    def _encoders(self):
        return np.rint(self.data.qpos[7:9] * (TICKS / math.tau))

    def _reflect(self, idx, beams, vectors, ranges):
        """One outbound bounce and its reciprocal return, with no second mirror."""
        m, d = self.model, self.data
        incident = vectors[beams]
        points = d.site_xpos[self._lidar] + incident * ranges[beams, None]
        # A mirror is an oriented box. Find the face hit in its local frame.
        # This also handles the side faces and works before mj_multiRay normals.
        rotation = d.geom_xmat[idx].reshape(3, 3)
        local = (points - d.geom_xpos[idx]) @ rotation
        faces = np.argmax(np.abs(local / m.geom_size[idx]), axis=1)
        normals = rotation.T[faces]
        reflected = incident - 2 * (incident * normals).sum(axis=1, keepdims=True) * normals
        geom = np.empty(1, np.int32)
        epsilon = 1e-6  # start just clear of the surface, then restore this length
        for beam, point, direction in zip(beams, points, reflected):
            distance = mj.mj_ray(m, d, point + epsilon*direction, direction,
                                 self._groups, True, -1, geom)
            total = ranges[beam] + epsilon + distance
            if distance < 0 or geom[0] in self._mirrors or total > MAX_RANGE:
                ranges[beam] = np.inf
            else:
                ranges[beam] = total

    def advance(self, v, w, dt=.05):
        """Drive for dt seconds. Return linear/angular wheel odometry, not truth."""
        steps = round(dt / STEP)
        if steps < 1 or not math.isclose(steps * STEP, dt):
            raise ValueError(f"dt must be a positive multiple of {STEP}")
        if not (math.isfinite(v) and math.isfinite(w)):
            raise ValueError("Non-finite drive command")
        m, d = self.model, self.data
        d.ctrl[:] = np.clip([v - w*TRACK/2, v + w*TRACK/2], -.5, .5) / RADIUS
        start = self._encoders()
        for _ in range(steps):
            if self._patches:
                self._traction()
            mj.mj_step(m, d)
            if getattr(self, "imu", None) is not None:
                self.imu.cpu_substep(d)
            self.contact_kind = self._contact()
            if self.contact_kind:
                self.last_contact_kind = self.contact_kind
                # Debounce rebound across physics substeps, not control frames.
                if d.time - self._last_hit > .05:
                    self.contacts += 1
                self._last_hit = d.time
        self.wheels[:] = (self._encoders() - start) * (math.tau * RADIUS / (TICKS * dt))
        left, right = self.wheels
        return float((left + right) / 2), float((right - left) / TRACK)

    def scan(self):
        """One instantaneous 360° LD19 sweep. Caller schedules it at 10 Hz."""
        m, d = self.model, self.data
        # mj_step leaves derived body/site positions one integrator step behind.
        mj.mj_fwdPosition(m, d)
        vectors = self._rays @ d.site_xmat[self._lidar].reshape(3, 3).T
        ranges = np.empty(BEAMS)
        mj.mj_multiRay(m, d, d.site_xpos[self._lidar], vectors.ravel(),
                       self._groups, True, -1, self._ids, ranges, *_NORMAL_ARG, BEAMS, MAX_RANGE)
        ranges[(ranges < .03) | (ranges > MAX_RANGE)] = np.inf
        # Undistorted ranges and hit flags are for scoring coverage only.
        self.raw_ranges[:] = ranges
        self.mirror_hits.fill(False)
        for idx, (dropout, reflect, _) in self._mirrors.items():
            hits = np.flatnonzero((self._ids == idx) & np.isfinite(self.raw_ranges))
            self.mirror_hits[hits] = True
            chance = self._noise[idx].random(len(hits))
            ranges[hits[chance < dropout]] = np.inf
            bounce = hits[(chance >= dropout) & (chance < dropout + reflect)]
            if len(bounce):
                self._reflect(idx, bounce, vectors, ranges)
        return ranges
