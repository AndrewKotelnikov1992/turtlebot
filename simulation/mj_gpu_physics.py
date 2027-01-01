"""Vectorised MuJoCo Warp drive model for offline policy training only.

The robot uses the CPU scene's MJCF, including free chassis, wheel joints,
actuator limits and rear skids. A world has a fixed bank of axis-aligned box
shapes. Their positions and enabled flags change independently on each reset.
The terrain is rigid, including any low carpet boxes. Wall time, ground truth,
and contact flags here must never be treated as real robot measurements.
"""
import math

import mujoco as mj
import mujoco_warp as mjw
import torch
import warp as wp

from mj_scene import RADIUS, TICKS, TRACK, _robot


# Training uses a 5 ms solver tick instead of the CPU scene's 2.5 ms. The
# contact time constant is set to two ticks to keep the implicit solve stable.
STEP = .005


@wp.kernel
def _accumulate(nacon: wp.array(dtype=int), worldid: wp.array(dtype=int),
                geom: wp.array(dtype=wp.vec2i), dist: wp.array(dtype=float),
                kinds: wp.array2d(dtype=int), chassis: int,
                hits: wp.array(dtype=int)):
    # Contact records are pooled across worlds and regenerated every substep.
    # Record even short impacts. Only a chassis strike counts on a carpet.
    i = wp.tid()
    if i < nacon[0] and dist[i] <= 0.0:
        a = wp.min(geom[i][0], geom[i][1])
        b = wp.max(geom[i][0], geom[i][1])
        if a >= 1 and a <= kinds.shape[1]:
            w = worldid[i]
            kind = kinds[w, a - 1]
            if kind != 0 and (kind != 3 or b == chassis):
                wp.atomic_max(hits, w, 1)


def model(half_sizes):
    """Build the host MJCF once. Geom 0 is the plane, geoms 1..K are boxes."""
    boxes = []
    for i, size in enumerate(half_sizes):
        hx, hy, hz = map(float, size)
        if not all(math.isfinite(x) and x > 0 for x in (hx, hy, hz)):
            raise ValueError("Boxes require positive finite half-extents")
        boxes.append(f'<body mocap="true" pos="{20+i} 0 {hz}">'
                     f'<geom type="box" size="{hx} {hy} {hz}"/></body>')
    if not boxes:
        raise ValueError("Provide at least one box slot")
    robot, drives = _robot(.8)
    return mj.MjModel.from_xml_string(f"""
      <mujoco model="Turtlebot">
        <compiler angle="radian" autolimits="true"/>
        <option timestep="{STEP}" integrator="implicitfast" cone="elliptic"
                impratio="5" iterations="4" ls_iterations="6" ccd_iterations="20"/>
        <default>
          <geom solref=".01 1" solimp=".95 .99 .001" contype="1" conaffinity="2"/>
          <default class="robot">
            <geom group="1" contype="2" conaffinity="1"/>
          </default>
        </default>
        <worldbody>
          <geom type="plane" size="0 0 .1"/>
          {''.join(boxes)}
          {robot}
        </worldbody>
        <actuator>{drives}</actuator>
      </mujoco>""")


class Physics:
    """All control and reset tensors use the same device as the simulation.

    reset(mask[N], poses[N,3], boxes[N,K,5], grip[N] optional)
    uses full tensors, modifying only masked worlds. Poses are axle x,y,yaw.
    Box fields are x,y,hx,hy,kind. The last three dimensions of the physical
    geometry (hx,hy,hz) are fixed at construction, not rescaled from the scan.
    step(command[N,2]) takes m/s, rad/s. Results are (pose, wheel odometry).
    """

    def __init__(self, num_envs, half_sizes, device="cuda:0", dt=.05, imu=False):
        self.steps = round(dt / STEP)
        if self.steps < 1 or not math.isclose(self.steps * STEP, dt):
            raise ValueError(f"Control dt must be a positive multiple of {STEP}")
        if num_envs < 1:
            raise ValueError("Need at least one world")
        self.device = torch.device(device)
        self.n, self.dt = num_envs, dt
        self.host = model(half_sizes)
        self.k = self.host.nmocap
        self._chassis = self.host.geom("chassis").id
        self._tyres = [self.host.geom(s).id for s in ("left", "right")]
        wp.init()
        self._wp_device = wp.device_from_torch(str(self.device))
        self._graph = None
        with wp.ScopedDevice(self._wp_device):
            self.m = mjw.put_model(self.host, batch_sizes={"geom_friction": self.n})
            # Iteration counts are deliberately capped. Keep all contact and
            # memory-capacity warnings as well as numerical error detection.
            self.m.opt.warn_overflow &= ~(mjw.OverflowType.ITERATIONS |
                                          mjw.OverflowType.LS_ITERATIONS)
            self.d = mjw.make_data(self.host, nworld=self.n, nconmax=24, njmax=96)
            self._hits = wp.zeros(self.n, dtype=wp.int32)
            self._kinds = wp.zeros((self.n, self.k), dtype=wp.int32)
            self.imu = None
            if imu:
                from mj_virtual_imu import VirtualIMU
                self.imu = VirtualIMU(self.n, self.device, steps=self.steps)
            if self._wp_device.is_cuda:
                # Warp captures on a non-default stream. Replay on the calling
                # PyTorch stream to order ctrl/reset writes and state reads.
                self._substep()
                wp.synchronize_device(self._wp_device)
                with wp.ScopedCapture() as capture:
                    self._substep()
                self._graph = capture.graph
        self._q = wp.to_torch(self.d.qpos)
        self._ctrl = wp.to_torch(self.d.ctrl)
        self._mocap = wp.to_torch(self.d.mocap_pos)
        self._friction = wp.to_torch(self.m.geom_friction)
        self._kind = wp.to_torch(self._kinds)
        self._hit = wp.to_torch(self._hits)
        self._overflow = wp.to_torch(self.d.overflow)
        self._clear = [wp.to_torch(a) for a in (self.d.qvel, self.d.qacc_warmstart,
                                                self.d.qacc, self.d.ctrl)]
        self._time = wp.to_torch(self.d.time)
        self.pose = torch.zeros((self.n, 3), device=self.device)
        self.speed = torch.zeros((self.n, 2), device=self.device)
        self.fallen = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.contacts = torch.zeros_like(self.fallen)

    def _substep(self):
        mjw.step(self.m, self.d)
        if self.imu is not None:
            self.imu.substep(self.d)
        c = self.d.contact
        wp.launch(_accumulate, dim=self.d.naconmax,
                  inputs=[self.d.nacon, c.worldid, c.geom, c.dist,
                          self._kinds, self._chassis, self._hits])

    @torch.no_grad()
    def reset(self, mask, poses, boxes, grip=None):
        if mask.shape != (self.n,) or poses.shape != (self.n, 3) or boxes.shape != (self.n, self.k, 5):
            raise ValueError("Expected mask[N], poses[N,3] and boxes[N,K,5]")
        active = mask[:, None]
        angle = poses[:, 2] / 2
        q = torch.zeros_like(self._q)
        q[:, :2], q[:, 2] = poses[:, :2], RADIUS
        q[:, 3], q[:, 6] = angle.cos(), angle.sin()
        self._q.copy_(torch.where(active, q, self._q))
        for a in self._clear:
            a.masked_fill_(active, 0)
        self._time.masked_fill_(mask, 0)
        self._overflow.masked_fill_(mask, 0)
        self._kind.copy_(torch.where(active, boxes[..., 4].int(), self._kind))
        xy = torch.where(boxes[..., 4:5] != 0, boxes[..., :2], 20.)
        self._mocap[..., :2].copy_(torch.where(active[..., None], xy, self._mocap[..., :2]))
        if grip is not None:
            if grip.shape != (self.n,):
                raise ValueError("Expected tyre grip[N]")
            for tyre in self._tyres:
                mu = self._friction[:, tyre, 0]
                mu.copy_(torch.where(mask, grip, mu))
        self.pose = torch.where(active, poses, self.pose)
        self.speed = self.speed.masked_fill(active, 0.)
        self.contacts = self.contacts & ~mask
        self.fallen = self.fallen & ~mask

    @torch.no_grad()
    def step(self, command):
        if command.shape != (self.n, 2):
            raise ValueError("Expected linear and angular drive commands[N,2]")
        v, w = command.unbind(-1)
        w = w * (TRACK / 2)
        self._ctrl.copy_(torch.stack((v - w, v + w), -1).clamp(-.5, .5) / RADIUS)
        start = (self._q[:, 7:9] * (TICKS / math.tau)).round()
        self._hit.zero_()
        if self._graph is not None:
            stream = wp.stream_from_torch(self.device)
            for _ in range(self.steps):
                wp.capture_launch(self._graph, stream=stream)
        else:
            with wp.ScopedDevice(self._wp_device):
                for _ in range(self.steps):
                    self._substep()

        q = self._q
        end = (q[:, 7:9] * (TICKS / math.tau)).round()
        left, right = ((end - start) * (math.tau * RADIUS / (self.dt * TICKS))).unbind(-1)
        w, x, y, z = q[:, 3:7].unbind(-1)
        yaw = torch.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        self.pose = torch.stack((q[:, 0], q[:, 1], yaw), -1)
        self.speed = torch.stack(((left+right)/2, (right-left)/TRACK), -1)
        self.contacts = self._hit != 0
        self.fallen = ((q[:, 2] < .012) | (q[:, 2] > .085) | (x*x + y*y > .075)
                       | ~torch.isfinite(q).all(dim=1) | ((self._overflow & int(self.m.opt.warn_overflow)) != 0))
        return self.pose, self.speed
