"""Sensor-only evidence of a blocked forward approach for offline policies.

One 10 Hz frame in the same units as mj_gpu.Navigation.observe. The two
wheel channels are exactly recoverable from differential-drive twist.
A positive side cue means left. A zero cue also covers unknown/ambiguous
directions. No access to simulator contact timing or obstacle coordinates.
"""
import torch


HALF_TRACK = .21294 / 2
DIM = 8


class Evidence:
    def __init__(self, num_envs, device):
        self.prev = torch.zeros((num_envs, 4), device=device)
        self.slow = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.memory = torch.zeros(num_envs, device=device)
        self.side = torch.zeros_like(self.memory)

    @torch.no_grad()
    def augment(self, obs, reset):
        if obs.shape != (self.memory.shape[0], 105) or reset.shape != self.memory.shape:
            raise ValueError("Expected one 105-channel frame and a reset flag per world")
        u, turn = obs[:, 99]/5, obs[:, 100]/.7
        wheel, yaw = obs[:, 101]/5, obs[:, 102]/.7
        body, rotation = obs[:, 103]/5, obs[:, 104]/.7
        left, right = wheel-HALF_TRACK*yaw, wheel+HALF_TRACK*yaw
        ul, ur = u-HALF_TRACK*turn, u+HALF_TRACK*turn
        last_u, last_turn, last_wheel, last_yaw = self.prev.unbind(1)
        # A command ramp, planned turn or a single delayed start is weak
        # evidence. Require loss of motion relative to a forward command.
        ahead = (u > .055) & (last_u > .035) & (u >= last_u-.012) & ~reset
        slow = ahead & (body < .45*u)
        drop = (last_wheel-wheel > .023) & (last_wheel > .05)
        slipping = (wheel > .065) & (body < .28*wheel)
        blocked = slow & (drop | ((self.slow | slipping) & (u > .082)))
        # Signed difference of left and right velocity losses, corrected
        # for a change in the requested yaw rate. 1.5 ticks per 100 ms.
        asymmetry = 2*HALF_TRACK*((yaw-last_yaw)-(turn-last_turn))
        straight = (turn.abs() < .18) & (last_turn.abs() < .18)
        consistent = ((rotation-turn)*asymmetry >= 0) | ((rotation-turn).abs() < .09)
        trusted = straight & consistent & (asymmetry.abs() > .0097)
        cue = torch.where(trusted, asymmetry.sign(), 0.)
        # Keep the first hint during the release. A skid may have no side.
        latch = blocked & (self.memory < .3)
        self.memory = torch.where(latch, 1., (self.memory-.05).clamp_min(0.)).masked_fill(reset, 0.)
        self.side = torch.where(latch, cue, self.side).masked_fill(self.memory == 0, 0.)
        self.slow = slow
        self.prev = torch.stack((u, turn, wheel, yaw), 1)
        extra = torch.stack((left*4., right*4., (ul-left)*8., (ur-right)*8.,
                             (wheel-body)*8., asymmetry*12., self.memory,
                             self.memory*self.side), 1)
        return torch.cat((obs, extra.clamp(-1., 1.).masked_fill(reset[:, None], 0.)), 1)
