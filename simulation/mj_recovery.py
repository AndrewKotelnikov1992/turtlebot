"""Training-only credit for escaping a contact and resuming a local route.

All tensors are per world. Nothing in this module is a policy input.
"""
import torch


class Recovery:
    def __init__(self, distance):
        self.best = distance.clone()
        self.mark = distance.clone()
        self.wait = torch.zeros_like(distance)
        self.grace = torch.zeros_like(distance)
        self.impact = distance.new_zeros((len(distance), 3))
        self.impact_distance = torch.zeros_like(distance)
        self.retreat = torch.zeros_like(distance)
        self.passed = torch.zeros_like(distance, dtype=torch.bool)

    def reset(self, done, distance):
        self.best = torch.where(done, distance, self.best)
        self.mark = torch.where(done, distance, self.mark)
        for field in (self.wait, self.grace, self.retreat, self.impact_distance, self.passed):
            field.masked_fill_(done, 0)
        self.impact.masked_fill_(done[:, None], 0.)

    def contact_limit(self, hit, hits, previous, command):
        # A change from +180 to -65 mm/s takes seven control ticks before
        # actuator latency. Give up to four extra ticks only for braking or
        # reversing. Holding the forward command still fails on tick eight.
        self.relief = hit & (hits > 1) & ((command < -.01) |
                                         ((previous > 0) & (command <= previous-.02)))
        self.grace = (self.grace + self.relief).clamp_max(4)
        return hits >= 8 + self.grace

    def reward(self, old, pose, distance, progress, align, hit, hits, veto,
               reached, stuck, timeout, invalid):
        first = hit & (hits == 1)
        self.impact = torch.where(first[:, None], old, self.impact)
        self.impact_distance = torch.where(first, distance, self.impact_distance)
        clear = (hits > 0) & ~hit & ~invalid
        # Credit actual motion away from the first contact along the original
        # body axis. Spinning, wheel slip, and repeating a retreat do not pay.
        x, y, yaw = self.impact.unbind(1)
        back = (x-pose[:, 0])*yaw.cos() + (y-pose[:, 1])*yaw.sin()
        retreat = torch.where(clear, back.clamp_max(.08), 0.)
        release = (retreat-self.retreat).clamp_min(0.)
        self.retreat += release
        passed = clear & ~self.passed & (distance < self.impact_distance-.10)
        self.passed |= passed
        # Maximum credit per episode: .08*14 + .75 = 1.87 < first hit 2.4.
        # Pay more for new ground than for retracing the same few centimetres.
        gain = (self.best-distance).clamp_min(0.)
        self.best = torch.minimum(self.best, distance)
        # Reset the watchdog only on a new 2 cm milestone. Allow time for
        # an initial pivot and one escape, never renew it on repeat touches.
        advanced = distance <= self.mark-.02
        self.mark = torch.where(advanced, distance, self.mark)
        self.wait = (self.wait + 1).masked_fill(advanced | first, 0.)
        delayed = ((self.wait-24.)/28.).clamp(0., 1.)
        return (8.*progress + 4.*gain + .7*align - .013 - .055*delayed
                - .045*veto - .6*hit + .48*self.relief - 1.8*first
                + 14.*release + .75*passed + 6.*reached
                - 3.*stuck - 3.*timeout - 6.*invalid)
