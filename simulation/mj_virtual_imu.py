"""Synthetic planar IMU features for an *offline* sensor ablation.

Collect the free body's inertial motion at 200 Hz, including impulses shorter
than a policy frame. X forward, Y left, positive yaw counterclockwise. Noise,
bandwidth and mounting height are hypotheses until hardware traces exist.
No contact, world layout, wheel readings or motor commands enter the sensor.
"""
import torch

try:
    import warp as wp
except ImportError:  # CPU apartment replay uses only native MuJoCo and Torch.
    wp = None


DIM = 6
MIRROR = (1, -1, -1, -1, 1, -1)


if wp is not None:
    @wp.kernel
    def _record(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                qacc: wp.array2d(dtype=float), cursor: wp.array(dtype=int),
                sample: wp.array3d(dtype=float)):
        lane = wp.tid()
        tick = cursor[lane]
        for i in range(4):
            sample[lane, tick, i] = qpos[lane, i+3]
        for i in range(3):
            sample[lane, tick, i+4] = qvel[lane, i+3]
        for i in range(6):
            sample[lane, tick, i+7] = qacc[lane, i]
        cursor[lane] = (tick+1) % sample.shape[1]


def _signals(samples):
    """Horizontal specific force at the mounting point and body yaw rate.

    MuJoCo's free joint uses global translation and body angular coordinates.
    Project (acceleration - gravity) onto the two body axes, then add the
    angular and centripetal acceleration at the offset under the lidar.
    """
    w, x, y, z, p, q, r, ax, ay, az, dp, dq, dr = samples.unbind(-1)
    az = az + 9.81
    forward = (1-2*(y*y+z*z))*ax + 2*(x*y+w*z)*ay + 2*(x*z-w*y)*az
    lateral = 2*(x*y-w*z)*ax + (1-2*(x*x+z*z))*ay + 2*(y*z+w*x)*az
    rx, rz = -.0331, .02
    forward += dq*rz - (q*q+r*r)*rx + p*r*rz
    lateral += dr*rx - dp*rz + q*(p*rx+r*rz)
    return torch.stack((forward, lateral, r), -1)


class VirtualIMU:
    """One read per control frame. Call read(reset_mask) before first motion."""

    def __init__(self, num_envs, device, steps=20, noisy=True):
        if num_envs < 1 or steps < 1:
            raise ValueError("Expected positive batch and sample counts")
        self.n, self.steps = num_envs, steps
        self.device = torch.device(device)
        self.noisy = noisy
        self.raw = torch.zeros(num_envs, steps, 13, device=self.device)
        self.cursor = torch.zeros(num_envs, device=self.device, dtype=torch.int32)
        self._buffers = None
        self._native = None
        self.rng = torch.Generator(device=self.device)
        self.scale = self.raw.new_tensor([20., 6., 1.5, .4, 3., 1.5])
        self.bias_span = self.raw.new_tensor([.08, .08, .02])
        self.jitter = self.raw.new_tensor([.065, .065, .006])
        self.seed(0)

    def seed(self, seed):
        self.rng.manual_seed(int(seed) ^ 0x69554D)
        self.raw.zero_()
        self.cursor.zero_()
        self._tick = 0
        self.fresh = torch.ones(self.n, device=self.device, dtype=torch.bool)
        self.bias = self.raw.new_zeros(self.n, 3)
        self.sigma = self.raw.new_zeros(self.n, 3)
        self.last = self.raw.new_zeros(self.n)

    def substep(self, data):
        """Immediately after mjw.step, including inside the captured graph."""
        if self._buffers is None:
            self._buffers = (wp.from_torch(self.cursor), wp.from_torch(self.raw))
        wp.launch(_record, dim=self.n, inputs=[data.qpos, data.qvel, data.qacc,
                                               *self._buffers])

    def cpu_substep(self, data):
        """Immediately after each 2.5 ms native MuJoCo step, including both PID halves."""
        if self._native is None:
            if self.device.type != "cpu" or self.n != 1:
                raise ValueError("Native replay requires one CPU world")
            self._native = self.raw.new_zeros(1, 2*self.steps, 13)
            self._rows = self._native[0].numpy()
        if self._tick >= 2*self.steps:
            raise ValueError("Too many native ticks before IMU read")
        row = self._rows[self._tick]
        row[:4] = data.qpos[3:7]
        row[4:7] = data.qvel[3:6]
        row[7:] = data.qacc[:6]
        self._tick += 1

    @torch.no_grad()
    def read(self, reset):
        if reset.shape != (self.n,) or reset.dtype != torch.bool:
            raise ValueError("Expected one boolean reset flag per world")
        if self._native is None:
            # The initialization substeps used to build the Warp graph can
            # leave a partial frame. Every following frame starts at index 0.
            self.cursor.zero_()
            values = _signals(self.raw)
        else:
            if self._tick != 2*self.steps and not bool(reset[0]):
                raise ValueError("Incomplete native IMU frame")
            values = _signals(self._native).reshape(1, self.steps, 2, 3).mean(2)
            self._tick = 0
        if self.noisy:
            # Draw a fixed number for all lanes irrespective of reset order.
            # This RNG is independent of layouts, lidar dropout and PPO.
            u = torch.rand(self.n, 6, generator=self.rng, device=self.device)
            bias = (2*u[:, :3]-1)*self.bias_span
            sigma = (.5+u[:, 3:])*self.jitter
            self.bias = torch.where(reset[:, None], bias, self.bias)
            self.sigma = torch.where(reset[:, None], sigma, self.sigma)
            noise = torch.randn(values.shape, generator=self.rng, device=self.device)
            values = values + self.bias[:, None] + noise*self.sigma[:, None]
        values = values.nan_to_num(0., posinf=0., neginf=0.)
        # Ignore solver settling in the first 10 ms after a reset. Never
        # difference angular rates across a world/episode boundary.
        skip = min(2, self.steps-1)
        values[:, :skip] = torch.where(self.fresh[:, None, None],
                                       values[:, skip:skip+1], values[:, :skip])
        ax, ay, gyro = values.unbind(-1)
        prev = torch.where(self.fresh, gyro[:, 0], self.last)
        change = torch.diff(gyro, dim=1, prepend=prev[:, None])
        self.last = gyro[:, -1].masked_fill(reset, 0.)
        self.fresh = reset.clone()
        # Both signed accelerations come from the same horizontal peak.
        peak = (ax.square()+ay.square()).argmax(1, keepdim=True)
        turn = change.abs().argmax(1, keepdim=True)
        features = torch.stack((ax.gather(1, peak)[:, 0], ay.gather(1, peak)[:, 0],
                                gyro.mean(1), change.gather(1, turn)[:, 0],
                                ax.mean(1), ay.mean(1)), 1)
        return (features/self.scale).clamp(-1., 1.).masked_fill(reset[:, None], 0.)
