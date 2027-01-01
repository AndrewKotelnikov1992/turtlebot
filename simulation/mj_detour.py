"""Short-lived obstacle memory and a bounded bypass for sensor-only policies.

All distances are in the frame of the *estimated* first stall. This layer
never sees simulator poses, scene labels or contact flags. Its requests
still pass through the usual slew limiter and independent lidar veto.
"""
import torch


FREE, BACK, OUT, ACROSS, IN, PASS, STOP = range(7)
EVIDENCE = 113
MEMORY = 10
INERTIAL = 6
FRAME = EVIDENCE + MEMORY + INERTIAL


class Detour:
    def __init__(self, n, device):
        zero = torch.zeros(n, device=device)
        self.phase = zero.long()
        self.attempt = zero.long()
        self.ticks = zero.long()
        self.vetoes = zero.long()
        self.x, self.y, self.yaw = zero.clone(), zero.clone(), zero.clone()
        self.retreat, self.direction = zero.clone(), zero.clone()
        self.previous = zero.clone()
        self.corner = zero.bool()

    def update(self, frame, reset, imu=None):
        # X forward, Y left. Integrate the measured displacement, including
        # the release: wheel rotation alone must not advance the manoeuvre.
        v, w = frame[:, 99]/5, frame[:, 100]/.7
        wheel = frame[:, 101]/5
        motion, rotation = frame[:, 103]/5, frame[:, 104]/.7
        sensor = frame.new_zeros(len(frame), INERTIAL) if imu is None else imu
        if imu is not None:
            rotation = .25*rotation + .75*sensor[:, 2]*1.5
        p = self.phase.masked_fill(reset, FREE)
        travel = motion * .1
        mid = self.yaw + rotation*.05
        self.x = (self.x + travel*mid.cos()).masked_fill(reset, 0.)
        self.y = (self.y + travel*mid.sin()).masked_fill(reset, 0.)
        self.yaw = (self.yaw + rotation*.1).masked_fill(reset, 0.)
        passed = (p == FREE) & (self.x > .43)
        self.attempt.masked_fill_(reset | passed, 0)
        self.ticks = (self.ticks+1).masked_fill(reset, 0)

        # A slow first packet is normal with motor breakaway and latency.
        # Look for loss of forward speed AND a mismatch in yaw or drive.
        twist = rotation-w
        trying = (v > .058) & (self.previous > .028) & (v >= self.previous-.012)
        lag = (motion < .55*v) & (wheel < .68*v)
        impact = ((twist.abs() > .22) & (rotation.abs() > .10) & (rotation*w <= .01))
        impact |= (v > .095) & (wheel.abs() < .018)
        if imu is not None:
            impact |= (sensor[:, 0] < -.20) & (motion < .55*v)
        # A pivot against a fixed corner pushes the axle backwards. Require
        # a nearby return as well, since motor stiction can look similar.
        pivot = ((w.abs() > .54) & (v.abs() < .009) & (frame[:, 18:79].amax(1) > .85)
                 & (wheel < -.009) & (motion < -.006) & (rotation.abs() < .56*w.abs()))
        suspect = (frame[:, 111] > .99) | (trying & lag & impact) | pivot
        self.previous = v.masked_fill(reset, 0.)

        # A visible upright is useful even though the foot lies below the
        # laser plane. Otherwise steer away from the impulse, or into space.
        left = frame[:, 54:80].amax(1)
        right = frame[:, 17:43].amax(1)
        side = torch.where(twist.abs() > .21, twist.sign(), frame[:, 112].sign())
        if imu is not None:
            side = torch.where(sensor[:, 3].abs() > .45, sensor[:, 3].sign(), side)
        gap = torch.where(left > right, -1., 1.)
        choice = torch.where(((left-right).abs() > .12) | (side == 0), gap, -side)
        moving = (p == ACROSS) | (p == PASS)
        blocked = ((p == OUT) | (p == IN) | moving) & (v == 0) & (w == 0)
        self.vetoes = (self.vetoes+1)*blocked
        trigger = ((suspect & ((p == FREE) | moving)) | (self.vetoes >= 5)) & ~reset
        first = trigger & (self.attempt == 0)
        self.direction = torch.where(first, choice, self.direction)
        corner = ~pivot & (torch.maximum(left, right) < .86) & ((wheel > .015) | ((left-right).abs() > .15))
        self.corner = torch.where(first, corner, self.corner)
        self.attempt += trigger.long()
        # Try a wider pass, then try the opposite side twice. Do not lose
        # the original bearing when a second approach hits the same foot.
        self.x.masked_fill_(first, 0.)
        self.y.masked_fill_(first, 0.)
        self.yaw.masked_fill_(first, 0.)
        sign = torch.where(self.attempt > 2, -self.direction, self.direction)
        wider = (self.attempt == 2) | (self.attempt == 4)
        self.retreat = (self.retreat-travel).masked_fill(trigger | reset, 0.)
        p = torch.where(trigger, BACK, p)
        p = torch.where(self.attempt > 4, STOP, p)

        # Turn only after freeing the swept front corner. A blocked reverse
        # must never trigger a blind turn. Bound each phase independently.
        self.heading = sign * (1.49 - .22*self.corner + .26*wider)
        error = torch.where((p == OUT) | (p == ACROSS), self.heading, 0.)-self.yaw
        aligned = (error.abs() < .095) & (w.abs() < .42)
        nxt = torch.where((p == BACK) & (self.retreat >= .165-.03*self.corner+.045*wider), OUT, p)
        nxt = torch.where((p == OUT) & aligned, ACROSS, nxt)
        nxt = torch.where((p == ACROSS) & (self.y*sign >= .46-.163*self.corner+.16*wider), IN, nxt)
        nxt = torch.where((p == IN) & aligned, PASS, nxt)
        nxt = torch.where((p == PASS) & (self.x >= .16), FREE, nxt)
        stalled = ((p == BACK) & (self.ticks >= 34)) | ((p != FREE) & (self.ticks >= 80))
        nxt = torch.where(stalled & ~trigger & (p == nxt), STOP, nxt)
        self.ticks.masked_fill_(trigger | (p != nxt), 0)
        self.phase = nxt
        active = (nxt != FREE)
        tracked = (self.attempt > 0)
        memory = torch.stack((self.x, self.y, self.yaw.cos(), self.yaw.sin(),
                              sign, self.attempt*.25, self.retreat, nxt/6.,
                              active, wider), 1).clamp(-1., 1.)
        return torch.cat((frame, memory * tracked[:, None], sensor), 1)

    def action(self, policy):
        p = self.phase
        target = torch.where((p == OUT) | (p == ACROSS), self.heading, 0.)
        error = target-self.yaw
        # Slew is 1.6 rad/s². Start braking before reaching the heading.
        spin = error.sign() * (2.5*error.abs()).sqrt().clamp(.65, 1.3)/1.35
        spin = torch.where(error.abs() < .06, 0., spin)
        cruise = (p == ACROSS) | (p == PASS)
        # PPO can trim the traverse without overriding a mandatory release.
        throttle = torch.where(cruise, .94+.06*policy[:, 0], -.04/.14)
        throttle = torch.where(p == BACK, -1., throttle)
        steer = torch.where((p == OUT) | (p == IN), spin, 0.)
        steer = torch.where(cruise, (2.6*error + .09*policy[:, 1]).clamp(-.48, .48), steer)
        return torch.where((p == FREE)[:, None], policy, torch.stack((throttle, steer), 1))
