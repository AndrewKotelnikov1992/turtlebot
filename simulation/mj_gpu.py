"""Offline local goal navigation with independent MuJoCo Warp worlds.

The inputs use only body-frame observations. Target and motion estimates
come from noisy simulated localisation. Exact pose, contact flags and map
geometry are reserved for the sensor models, supervision and scoring.
"""
import math

import torch

from mj_gpu_lidar import BAR, CARPET, LIDAR_X, MIRROR, WALL, scan
from mj_gpu_physics import Physics
from mj_evidence import Evidence
from mj_contact import CONTACT_SCENARIOS, apply_contact_layouts
from mj_recovery import Recovery
from mj_detour import Detour
from mj_mirror import mirror_pairs, PairCursor

DT = .1
BEAMS = 96
MAX_STEPS = 200
# Two long walls, two end walls, door jambs, chair legs, the low foot and
# upright of an ironing board, a 1 cm carpet, mirror and a near-start wall.
SIZES = ((3.5, .04, .4), (3.5, .04, .4), (.04, 3.5, .4), (.04, 3.5, .4),
         (.05, 1.4, .4), (.05, 1.4, .4), (.022, .022, .25), (.022, .022, .25),
         (.025, .24, .0175), (.022, .022, .3), (.29, .38, .005),
         (.025, .49, .6), (.04, .56, .3))
SCENARIOS = ("open", "turn", "door", "legs", "bar", "carpet", "mirror", "tight",
             "near_bar", "clutter")


def layouts(random, scenario=None):
    """Sample start/goal pairs with a free route around each obstacle.

    Generate the local segment in a common frame. Orientation of the robot
    relative to the segment is random. No global heading reaches the policy.
    """
    u = random
    n = u.shape[0]
    task = (u[:, 0] * len(SCENARIOS)).long()
    if scenario is not None:
        task.fill_(SCENARIOS.index(scenario))
    easy = task < 2
    sign = torch.where(u[:, 1] < .5, -1., 1.)
    length = torch.where(easy, .47 + 1.14*u[:, 2], 1.32 + .75*u[:, 2])
    goal_y = (u[:, 3]-.5)*.8
    goal = torch.stack((length, goal_y), 1)
    start = u.new_zeros((n, 3))
    yaw = torch.where(task == 0, (u[:, 4]-.5)*1.3, (u[:, 4]-.5)*math.tau)
    start[:, 2] = torch.where(task == 7, math.pi + .3*(u[:, 4]-.5), yaw)
    start[:, 2] = torch.where(task == 8, .16*(u[:, 4]-.5), start[:, 2])
    boxes = u.new_zeros((n, len(SIZES), 5))
    boxes[:, :, 2:4] = u.new_tensor(SIZES)[None, :, :2]

    def place(i, x, y, kind=WALL, enabled=None):
        boxes[:, i, 0], boxes[:, i, 1] = x, y
        boxes[:, i, 4] = kind if enabled is None else kind * enabled

    place(0, .6, 1.04 + u[:, 5]*1.3)
    place(1, .6, -1.04 - u[:, 6]*1.3)
    place(2, -.55 - 1.4*u[:, 7], 0.)
    place(3, length + .48 + u[:, 8], 0.)
    mid = length*.5
    gap = .29 + u[:, 9]*.24
    centre = goal_y*.5 + sign*u[:, 10]*.47
    door = (task == 2) | (task == 9)
    place(4, mid, centre + gap + 1.4, enabled=door)
    place(5, mid, centre - gap - 1.4, enabled=door)
    leg_y = goal_y*.5 + (u[:, 11]-.5)*.46
    # Randomly offset a pair of chairs on either side of a doorway.
    crowded = task == 9
    legs = (task == 3) | crowded
    place(6, torch.where(crowded, .52*mid, mid),
          torch.where(crowded, centre-sign*(gap+.08), leg_y), enabled=legs)
    place(7, torch.where(crowded, 1.48*mid, mid+.15*(u[:, 12]-.5)),
          torch.where(crowded, centre+sign*(gap+.08), leg_y+sign*(.34+.3*u[:, 13])), enabled=legs)
    y = goal_y*.5 + sign*(.15+.24*u[:, 14])
    # Low foot a few centimetres ahead. The upright is visible off axis.
    near = task == 8
    bar = (task == 4) | near
    bx = torch.where(near, .083+.07*u[:, 12], mid)
    by = torch.where(near, sign*(.15+.16*u[:, 14]), y)
    place(8, bx, by, BAR, bar)
    place(9, bx, by + sign*.18, enabled=bar)
    place(10, mid, goal_y*.5 + sign*(.32+.36*u[:, 15]), CARPET, task == 5)
    place(11, mid, goal_y*.5 + sign*(.41+.38*u[:, 16]), MIRROR, task == 6)
    place(12, -.155 - .09*u[:, 17], 0., enabled=task == 7)
    # Friction, breakaway/rolling speed scales, one-frame latency, wheel bias.
    drive = torch.stack((.48 + .55*u[:, 18], .015+.055*u[:, 19], .86+.24*u[:, 20],
                         (u[:, 21] < .28).float(), (u[:, 22]-.5)*.07), 1)
    return start, goal, boxes, drive, task


def shield(points, cmd):
    """Approximate the independent swept-body lidar stop in motion.blocked.

    A blocked command is stopped as a whole. A subsequent action can still
    turn the other way or back out. Low obstacles are deliberately invisible.
    """
    x, y = points
    v, w = (t[:, None] for t in cmd.unbind(1))
    straight = w.abs() < .001
    axial = torch.where(v > 0, (x > 0) & (x < .14+.55*v),
                        (x < 0) & (x > -.32+.55*v))
    stop = ((y.abs() < .165) & axial & straight & (v != 0)).any(1)
    for t in (0., .2, .4, .6):
        a = w*t
        c, s = a.cos(), a.sin()
        dx, dy = x-v*t*sinc(a), y-v*t*sinc(a*.5)*torch.sin(a*.5)
        ahead, side = dx*c+dy*s, dy*c-dx*s
        stop |= ((~straight) & (ahead > -.27) & (ahead < .105) & (side.abs() < .16)).any(1)
    return stop


def sinc(a):
    return torch.sinc(a/math.pi)


class Navigation:
    scenario_names = SCENARIOS

    def __init__(self, num_envs, device, seed, scenario=None, evidence=False, focus=0.,
                 contact_fraction=0., recovery=False, mirror=False, detour=False, imu=False,
                 retry_trials=False, retry_mix=False):
        self.n = num_envs
        self.device = torch.device(device)
        self.scenario = scenario
        if not 0 <= focus < 1:
            raise ValueError("Expected focus in [0,1)")
        self.focus = focus
        if not 0 <= contact_fraction <= 1:
            raise ValueError("Expected contact_fraction in [0,1]")
        self.contact_fraction = contact_fraction
        self.train_recovery = recovery
        self.retry_trials = retry_trials
        if retry_mix and (retry_trials or not recovery):
            raise ValueError("Mixed horizons are only for recovery training")
        # A fixed quarter of the training worlds can exercise longer retries.
        # Neither the time budget nor the contact counter enters observations.
        self.extended = (torch.arange(num_envs, device=self.device) % 4 == 0
                         if retry_mix else None)
        if (imu and not detour) or (detour and not evidence):
            raise ValueError("IMU requires detour, detour requires wheel evidence")
        if mirror and num_envs % 2:
            raise ValueError("Paired training needs an even number of worlds")
        self.mirror = mirror
        self.detour = Detour(num_envs, self.device) if detour else None
        if contact_fraction or scenario in CONTACT_SCENARIOS:
            self.scenario_names = SCENARIOS + CONTACT_SCENARIOS
        self.evidence = Evidence(num_envs, self.device) if evidence else None
        self.rng = torch.Generator(device=self.device)
        self.seed = seed
        self.physics = Physics(num_envs, SIZES, device=device, dt=DT, imu=imu)
        self.angles = torch.arange(BEAMS, device=self.device) * (math.tau/BEAMS) - math.pi
        self.ray_x, self.ray_y = self.angles.cos(), self.angles.sin()

    def sample(self, count):
        if self.mirror:
            count //= 2
        u = self.rand(count, 23)
        if self.focus and self.scenario is None:
            # Oversample near starts and invisible floor hazards. Leave the
            # original distribution and random stream intact at evaluation.
            r = self.rand(count)
            hard = torch.where(r < self.focus*.46, .85,
                               torch.where(r < self.focus*.86, .55, .45))
            u[:, 0] = torch.where(r < self.focus, hard, u[:, 0])
        forced = self.scenario in CONTACT_SCENARIOS
        batch = layouts(u, None if forced else self.scenario)
        # No additional RNG draws in the original benchmark, even on restart.
        if forced or (self.contact_fraction and self.scenario is None):
            mask = self.rand(count) < (1. if forced else self.contact_fraction)
            apply_contact_layouts(u, *batch, mask, self.scenario)
        return mirror_pairs(batch, self.rng) if self.mirror else batch

    def rand(self, *shape):
        return torch.rand(*shape, device=self.device, generator=self.rng)

    @torch.no_grad()
    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.rng.manual_seed(self.seed)
        if self.mirror:
            self.pairs = PairCursor(self.device)
        if self.physics.imu is not None:
            self.physics.imu.seed(self.seed)
        self.frame = 0
        start, self.goal, self.boxes, self.drive, self.task = self.sample(self.n)
        self.age = torch.zeros_like(self.task)
        self.idle = torch.zeros_like(self.age)
        self.hits = torch.zeros_like(self.age)
        self.clear = torch.zeros_like(self.age)
        self.bout = torch.zeros_like(self.age)
        self.recontact = torch.zeros_like(self.age, dtype=torch.bool)
        self.attempts = torch.zeros_like(self.age)
        self.cmd = torch.zeros_like(self.goal)
        self.motion = torch.zeros_like(self.goal)
        if self.train_recovery:
            self.recovery = Recovery((self.goal - start[:, :2]).norm(dim=1))
        self.physics.reset(self.age == 0, start, self.boxes, self.drive[:, 0])
        return self.observe()

    def observe(self):
        pose, speed = self.physics.pose, self.physics.speed
        noise = self.rand(self.n, BEAMS+4) - .5
        scan_m = scan(pose, self.boxes, beams=BEAMS, subrays=3,
                      dropout=.012, step=self.frame, seed=self.seed)
        ranges = (scan_m + noise[:, :BEAMS]*.014).clamp(.03, 6.)
        self.points = ranges*self.ray_x + LIDAR_X, ranges*self.ray_y
        # A local navigation goal, never a global pose or a semantic label.
        err = self.goal - pose[:, :2]
        bearing = torch.atan2(err[:, 1], err[:, 0])-pose[:, 2]+noise[:, -1]*.03
        distance = (err.norm(dim=1)+noise[:, -2]*.02).clamp(0, 3.)
        aux = torch.stack((bearing.cos(), bearing.sin(), distance*.5,
                           self.cmd[:, 0]*5, self.cmd[:, 1]*.7,
                           speed[:, 0]*5, speed[:, 1]*.7,
                           self.motion[:, 0]*5+noise[:, -3]*.16,
                           self.motion[:, 1]*.7+noise[:, -4]*.08), 1)
        # Near objects get a larger signal, distant walls saturate smoothly.
        obs = torch.cat(((1. - ranges/2.).clamp_min(0.), aux.clamp(-2, 2)), 1)
        if self.evidence is not None:
            obs = self.evidence.augment(obs, self.age == 0)
        if self.detour is not None:
            sensor = self.physics.imu
            reset = self.age == 0
            obs = self.detour.update(obs, reset, sensor.read(reset) if sensor is not None else None)
        return obs

    def act(self, action):
        if self.detour is not None:
            action = self.detour.action(action)
        v, w = action.clamp(-1., 1.).unbind(1)
        # Bound acceleration. A strong turn request can initiate a pivot.
        v = (.04+.14*v) * (1.-((w.abs()-.55)/.35).clamp(0., 1.))
        w = w * torch.where(v.abs() < .01, 1.35, .70)
        v = self.cmd[:, 0] + (v-self.cmd[:, 0]).clamp(-.035, .035)
        w = self.cmd[:, 1] + (w-self.cmd[:, 1]).clamp(-.16, .16)
        requested = torch.stack((torch.where(v.abs()<.01, 0., v),
                                 torch.where(w.abs()<.08, 0., w)), 1)
        veto = shield(self.points, requested)
        # Mask any pending command on veto. Apply delays and static friction
        # inside the simulated plant, not in the observations.
        delayed = torch.where(self.drive[:, 3:4] > 0, self.cmd, requested)
        self.cmd = requested.masked_fill(veto[:, None], 0.)
        v, w = delayed.unbind(1)
        left, right = v-.10647*w, v+.10647*w
        old_v, old_w = self.physics.speed.unbind(1)
        base = self.drive[:, 1]
        def motor(target, measured, sign):
            threshold = torch.where(measured.abs() < .009, base, .007)
            gain = self.drive[:, 2]+sign*self.drive[:, 4]
            return torch.where(target.abs() < threshold, 0., target*gain)
        l = motor(left, old_v-.10647*old_w, -1.)
        r = motor(right, old_v+.10647*old_w, 1.)
        actual = torch.stack(((l+r)*.5, (r-l)/.21294), 1)
        return actual.masked_fill(veto[:, None], 0.), veto

    def restart(self, done):
        # Amortise layout construction. Never use variable-size GPU indexing
        # or synchronise to find out which individual worlds just terminated.
        if (self.frame-1) % 40 == 0:
            self.bank = self.sample(self.n*4)
        if self.mirror:
            start, goal, boxes, drive, task = self.pairs.take(self.bank, done)
        else:
            which = torch.randint(4*self.n, (self.n,), generator=self.rng, device=self.device)
            start, goal, boxes, drive, task = (v[which] for v in self.bank)
        self.boxes = torch.where(done[:, None, None], boxes, self.boxes)
        self.goal = torch.where(done[:, None], goal, self.goal)
        self.drive = torch.where(done[:, None], drive, self.drive)
        self.task = torch.where(done, task, self.task)
        for t in (self.age, self.idle, self.hits, self.clear, self.bout, self.recontact, self.attempts):
            t.masked_fill_(done, 0)
        self.cmd.masked_fill_(done[:, None], 0.)
        self.motion.masked_fill_(done[:, None], 0.)
        if self.train_recovery:
            self.recovery.reset(done, (goal - start[:, :2]).norm(dim=1))
        self.physics.reset(done, start, self.boxes, self.drive[:, 0])

    @torch.no_grad()
    def step(self, action):
        old = self.physics.pose
        previous = self.cmd[:, 0]
        applied, veto = self.act(action)
        pose, _ = self.physics.step(applied)
        self.age += 1
        self.frame += 1
        invalid = self.physics.fallen | ~torch.isfinite(pose).all(1)
        pose = torch.where(invalid[:, None], old, pose)
        before, after = self.goal - old[:, :2], self.goal - pose[:, :2]
        distance = after.norm(dim=1)
        progress = before.norm(dim=1)-distance
        delta = pose - old
        dx = delta[:, 0]*old[:, 2].cos()+delta[:, 1]*old[:, 2].sin()
        dyaw = torch.atan2(delta[:, 2].sin(), delta[:, 2].cos())
        self.motion = torch.stack((dx, dyaw), 1)/DT
        stationary = (dx.abs() < .001) & (dyaw.abs() < .008)
        self.idle = (self.idle + 1)*stationary
        hit = self.physics.contacts
        self.recontact |= hit & (self.hits > 0) & (self.clear >= 3)
        self.bout = self.bout.masked_fill(self.clear >= 3, 0) + hit.long()
        self.clear = (self.clear + 1) * ~hit
        if self.detour is not None:
            self.attempts = torch.maximum(self.attempts, self.detour.attempt)
        self.hits = self.hits + hit.long()
        # A first scrape can still be followed by a recovery. Never train
        # through sustained pressure. Track clean arrival and recovery apart.
        collision = self.hits > 0
        reached = (distance < .145) & ~hit & ~invalid
        contact_limit = (self.recovery.contact_limit(hit, self.hits, previous, self.cmd[:, 0])
                         if self.train_recovery else self.hits >= 8)
        limit = MAX_STEPS
        if self.retry_trials or self.extended is not None:
            longer = (self.bout >= 8) | (self.hits >= 24)
            if self.retry_trials:
                contact_limit, limit = longer, 2*MAX_STEPS
            else:
                contact_limit = torch.where(self.extended, longer, contact_limit)
                limit = MAX_STEPS + MAX_STEPS*self.extended
        stuck = ((self.idle >= 24) | contact_limit) & ~reached & ~invalid
        timeout = (self.age >= limit) & ~reached & ~stuck & ~invalid
        done = reached | stuck | timeout | invalid
        # Potential differences reward turning toward the goal without
        # paying repeatedly for oscillations or remaining pointed at it.
        old_angle = torch.atan2(before[:, 1], before[:, 0]) - old[:, 2]
        angle = torch.atan2(after[:, 1], after[:, 0]) - pose[:, 2]
        align = angle.cos() - old_angle.cos()
        if self.train_recovery:
            reward = self.recovery.reward(old, pose, distance, progress, align, hit, self.hits,
                                          veto, reached, stuck, timeout, invalid)
        else:
            reward = (12.*progress + .7*align - .009 - .045*veto - .6*hit
                      - 1.8*(hit & (self.hits == 1)) + 6.*reached
                      - 2.*stuck - .8*timeout - 6.*invalid)
        info = dict(success=reached & ~collision, recovered=reached & collision,
                    collision=collision, stuck=stuck, timeout=timeout, invalid=invalid,
                    recontact=self.recontact.clone(), retried=self.attempts >= 2,
                    switched=self.attempts >= 3, retry_arrival=(self.attempts >= 2) & reached,
                    false_detour=(self.attempts > 0) & ~collision,
                    progress=progress, distance=distance, shield=veto)
        self.restart(done)
        return self.observe(), reward, done, info


def make_env(num_envs, device, seed, **kwargs):
    return Navigation(num_envs, device, seed, **kwargs)
