"""Offline RGB and visible-surface segmentation from the front MuJoCo camera.

Run with MUJOCO_GL=egl on a headless GPU. No middleware, devices or control
inputs. Use "with Camera(world) as camera" for a live native Physics scene.
The random dataset uses a second, graphics-only scene to avoid simulating
dynamics or recompiling MJCF for each independent exposure.
"""

import argparse
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from mj_scene import CAMERA_FOVY, CAMERA_Z, front_camera_xml

WIDTH, HEIGHT = 320, 240
FLOOR, OBSTACLE, CARPET, UNKNOWN = range(4)
SHARD = 128
LIGHTING = ("standard", "front", "dark")


def _exposure(renderer, data, labels):
    renderer.update_scene(data, camera="front")
    rgb = renderer.render()
    renderer.enable_segmentation_rendering()
    try:
        # Exactly the same pose, lens and z-buffer geometry in both passes.
        hits = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    ids = hits[..., 0]
    valid = (hits[..., 1] == mj.mjtObj.mjOBJ_GEOM) & (ids >= 0)
    mask = np.where(valid, labels[ids.clip(0, len(labels) - 1)], np.uint8(UNKNOWN))
    return rgb, mask


class Camera:
    """Optional renderer allocated only when visual observations are requested."""

    def __init__(self, world):
        self.world = world
        self.labels = np.full(world.model.ngeom, UNKNOWN, np.uint8)
        for i, kind in enumerate(world._kind):
            self.labels[i] = {None: FLOOR, "carpet": CARPET, "mirror": UNKNOWN}.get(kind, OBSTACLE)
        self.renderer = mj.Renderer(world.model, height=HEIGHT, width=WIDTH,
                                    max_geom=max(1000, world.model.ngeom + 32))

    def capture(self):
        mj.mj_fwdPosition(self.world.model, self.world.data)
        return _exposure(self.renderer, self.world.data, self.labels)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.renderer.close()


def _tiles(model, rng):
    """Fixed texture bank. Random material, orientation and tint per picture."""
    y, x = np.indices((256, 256))
    for i, start in enumerate(model.tex_adr):
        base = rng.normal(220, 4, x.shape)
        if i < 3:  # parquet and grain
            board = y // 32
            grain = rng.normal(0, 7, (256, 1)) + rng.normal(0, 14, (8, 1))[board, 0]
            seam = (y % 32 == 0) | ((x + board * 89) % 256 == 0)
            base += grain - 54 * seam
        elif i < 5:  # ceramic grouting
            base -= 72 * ((x < 2) | (y < 2))
        elif i == 5:
            base += rng.normal(0, 22, x.shape)
        elif i == 6:
            base -= 65 * (np.abs((x+y) % 96 - 48) < 14)
        else:
            base -= 55 * ((x // 32 + y // 32) % 2)
        pixels = model.tex_data[start:start + x.size * 3].reshape(256, 256, 3)
        pixels[:] = base.clip(0, 255).astype(np.uint8)[..., None]


def _studio():
    assets = ''.join(
        f'<texture name="t{i}" type="2d" builtin="flat" width="256" height="256"/>'
        f'<material name="m{i}" texture="t{i}" texuniform="true" texrepeat="{scale} {scale}"/>'
        for i, scale in enumerate((.9, 1.4, 1.8, 1.6, 3., 3., 1.4, 2.3)))
    shapes = ['box'] * 11 + ['cylinder'] * 6 + ['capsule'] * 8
    geoms = ''.join(f'<geom type="{kind}" size=".01 .01 .01"/>' for kind in shapes)
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <statistic center="1 0 .4" extent="3"/>
      <visual><map znear=".001" zfar="10"/><quality offsamples="0" shadowsize="512"/></visual>
      <asset>{assets}</asset>
      <worldbody>
        {front_camera_xml()}
        <light pos="1 0 2" dir="0 0 -1" cutoff="80" exponent="1" castshadow="true"/>
        {geoms}
      </worldbody>
    </mujoco>""")


def _yaw(a):
    s, c = math.sin(a), math.cos(a)
    return c, -s, 0., s, c, 0., 0., 0., 1.


def _front_light(rgb, renderer, fovy, pitch, height, rng):
    """Approximate two white LEDs using the visible metric depth buffer.

    Fixed-function OpenGL lights shade the floor at polygon vertices, several
    metres outside the beam. Evaluate diffuse falloff per pixel instead. The
    camera and lamps share an X position. No class labels enter the shading.
    No indirect lighting or cast shadows from geometry outside the view.
    """
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    focal = .5 * HEIGHT / math.tan(.5 * math.radians(fovy))
    u = (np.arange(WIDTH, dtype=np.float32) + .5 - WIDTH/2) / focal
    v = (np.arange(HEIGHT, dtype=np.float32)[:, None] + .5 - HEIGHT/2) / focal
    # Right, down, forward in the camera coordinate system. Obtain the
    # front-facing normal from tangents of P(u,v) = depth * (u,v,1).
    dv, du = np.gradient(depth, 1./focal)
    nz = depth + u*du + v*dv
    inv_norm = 1. / np.sqrt(du*du + dv*dv + nz*nz + 1e-12)
    drop = height - .036
    y = v*depth - math.cos(pitch)*drop
    z = depth - math.sin(pitch)*drop
    angle = math.radians(rng.uniform(8., 14.)) - pitch
    axis = math.cos(angle)*z + math.sin(angle)*y
    radiance = np.zeros_like(depth)
    for offset in (-.035, .035):
        x = u*depth - offset
        square = x*x + y*y + z*z
        distance = np.sqrt(square + 1e-8)
        cosine = ((nz*z - du*x - dv*y) * inv_norm / distance).clip(0, 1)
        beam = ((axis / distance - .35) / .65).clip(0, 1)
        radiance += beam*cosine / (.65 + 1.6*distance + 3.8*square)
    radiance *= rng.uniform(.72, 1.4)
    tone = np.array([rng.uniform(.86, 1.08), 1., rng.uniform(.8, 1.13)], np.float32)
    gain = radiance / (1. + .6*radiance)
    return (rgb * (gain[..., None] * tone + rng.uniform(.02, .08))).clip(0, 255).astype(np.uint8)


class Studio:
    """Draw independent near-floor indoor views with a reusable GL context."""

    def __init__(self, seed, lighting="standard"):
        if lighting not in LIGHTING:
            raise ValueError(f"Unknown lighting mode: {lighting}")
        self.lighting = lighting
        # Keep every draw affecting layout, pose, optics and textures identical.
        self.light_rng = np.random.default_rng([seed, 918])
        self.rng = np.random.default_rng(seed)
        self.model = _studio()
        _tiles(self.model, self.rng)
        self.data = mj.MjData(self.model)
        mj.mj_forward(self.model, self.data)
        self.labels = np.full(self.model.ngeom, OBSTACLE, np.uint8)
        self.labels[0], self.labels[4] = FLOOR, CARPET
        self.renderer = mj.Renderer(self.model, height=HEIGHT, width=WIDTH)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.renderer.close()

    def mark_low_objects(self):
        """Optional fine-grained ground truth for the offline detection benchmark."""
        self.labels[9] = 4       # Low horizontal support, independent of the upright.
        self.labels[17:25] = 5   # Cable capsules.

    def capture(self):
        # Only the visual transforms change. No forward dynamics call should
        # overwrite the scene between randomization and rendering.
        m, d = self.model, self.data
        u, integer = self.rng.uniform, self.rng.integers
        m.geom_rgba[:, 3] = 0.
        m.geom_matid[:] = -1
        pitch = u(-.08, .19)
        c, s = math.cos(pitch), math.sin(pitch)
        d.cam_xmat[0] = 0., s, -c, -1., 0., 0., 0., c, s
        d.cam_xpos[0, 2] = CAMERA_Z + u(-.005, .005)
        m.cam_fovy[0] = CAMERA_FOVY + u(-9, 9)
        tone = np.array([1., u(.85, 1.05), u(.68, 1.12)])
        m.vis.headlight.ambient[:] = u(.24, .69) * tone
        m.vis.headlight.diffuse[:] = u(.04, .37) * tone
        m.light_diffuse[0] = u(.25, .97) * tone
        d.light_xpos[0] = u(0., 2.), u(-1.5, 1.5), u(1.2, 2.8)
        if self.lighting != "standard":
            light = self.light_rng.uniform
            # Recover albedo from a neutral ambient render for per-pixel lamps.
            m.vis.headlight.ambient[:] = 1. if self.lighting == "front" else light(.012, .055)
            m.vis.headlight.diffuse[:] = 0.
            m.vis.headlight.specular[:] = 0.
            m.light_diffuse[0] = 0.
            m.light_specular[0] = 0.

        def tint(lo=.06, hi=.88):
            return np.clip(u(lo, hi) * u(.73, 1.19, 3), .02, 1.)

        def put(i, pos, size, color, angle=0., mat=-1):
            d.geom_xpos[i] = pos
            d.geom_xmat[i] = _yaw(angle)
            m.geom_size[i, :len(size)] = size
            m.geom_rgba[i, :3] = color
            m.geom_rgba[i, 3] = 1.
            m.geom_matid[i] = mat

        # The ground has no raised decoration. Even strong grout lines are
        # traversable. Walls and furniture disappear behind nearer surfaces.
        ground = tint(.25, .99)
        put(0, (0., 0., -.025), (9., 9., .025), ground, u(-math.pi, math.pi), integer(-1, 6))
        wall = tint(.33, .98)
        far, side = u(1.2, 4.7), u(.7, 2.1)
        put(1, (far, 0., .82), (.04, 5., .82), wall, u(-.21, .21))
        for i, sign in ((2, -1), (3, 1)):
            put(i, (2., side * sign, .9), (3., .04, .9), wall)
        if u() < .58:
            rx, ry, hz = u(.13, .52), u(.14, .74), u(.0025, .009)
            put(4, (rx + u(.1, .9), u(-.58, .58), hz), (rx, ry, hz), tint(.15, .95),
                u(-1., 1.), integer(5, 8))
        for i in range(5, 9):
            x, z = u(.6, far), u(.12, .8)
            put(i, (x, u(-x, x), z), (u(.05, .24), u(.07, .39), z), tint(), u(-1.5, 1.5))
        # Deliberately sample clear, leg-only, foot, cable and clutter views.
        mode = integer(6)
        for i in range(11, 11 + integer(1, 6)):
            x, z = u(.31, 1.6), u(.17, .49)
            put(i, (x, x * u(-1., 1.), z), (u(.009, .036), z), tint())
        if mode in (1, 2, 3, 5):
            x, y = u(.15, .81), u(-.22, .22)
            color = tint(.035, .68)
            a = u(-.85, .85)
            width, z = u(.12, .36), u(.008, .028)
            put(9, (x, y, z), (u(.009, .026), width, z), color, a)
            put(16, (x, y, .31), (u(.009, .024), .31), color)
        if mode in (3, 4, 5):
            # Connected thin capsules lying on the floor, not lines painted
            # on it. Nearly identical colour to the floor in some images.
            radius, color = u(.002, .0055), tint()
            x, y = u(.18, .66), -.38
            for i in range(17, 25):
                dx, dy = u(-.055, .055), .095
                length = math.hypot(dx, dy)
                put(i, (x + dx/2, y + dy/2, radius), (radius, length/2), color)
                a, b = dx/length, dy/length
                d.geom_xmat[i] = -b, 0., a, a, 0., b, 0., 1., 0.
                x, y = x + dx, y + dy
        rgb, mask = _exposure(self.renderer, d, self.labels)
        if self.lighting == "front":
            rgb = _front_light(rgb, self.renderer, m.cam_fovy[0], pitch, d.cam_xpos[0, 2],
                               self.light_rng)
        return rgb, mask


def generate(output, count, seed, lighting="standard"):
    if count < 1:
        raise ValueError("count must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.npz")):
        raise FileExistsError(f"Dataset directory already contains shards: {output}")
    with Studio(seed, lighting=lighting) as studio:
        for index, start in enumerate(range(0, count, SHARD)):
            n = min(count - start, SHARD)
            rgb = np.empty((n, HEIGHT, WIDTH, 3), np.uint8)
            mask = np.empty((n, HEIGHT, WIDTH), np.uint8)
            for i in range(n):
                rgb[i], mask[i] = studio.capture()
            filename = output / f"{index:06d}.npz"
            tmp = filename.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(stream, rgb=rgb, mask=mask)
            tmp.replace(filename)
            print(f"{start+n}/{count} {filename}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lighting", choices=LIGHTING, default="standard")
    args = parser.parse_args()
    generate(args.output, args.count, args.seed, args.lighting)
