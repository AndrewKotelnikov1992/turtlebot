"""Optional recovery starts in the existing fixed GPU box bank.

The laser sees the surrounding room and sometimes a vertical support.
The low crossbar itself only enters the physics simulation. Only the
supervisor receives the scenario ID.
"""
import torch

from mj_gpu_lidar import BAR, CHASSIS_X, HALF_SIDE, WALL


CONTACT_SCENARIOS = ("contact_left", "contact_right", "contact_center")
CONTACT_START = 10  # Preserve the ten original scenario IDs.


def apply_contact_layouts(u, start, goal, boxes, drive, task, mask, scenario=None):
    """Replace masked rows of mj_gpu.layouts in place, without drawing RNG.

    The axle starts at the origin. Positive body y means left. A slight
    inward yaw makes only the selected front corner touch the bar. The
    central case starts with the flat front face against the same bar.
    """
    variant = (u[:, 11] * len(CONTACT_SCENARIOS)).long()
    if scenario is not None:
        variant.fill_(CONTACT_SCENARIOS.index(scenario))
    center = variant == 2
    side = torch.where(variant == 0, 1., -1.)
    yaw = torch.where(center, 0., -side * (.04 + .28*u[:, 4]))

    # Place the near face at the support point of the *offset* chassis.
    # A 0.1–0.3 mm preload registers on the first solver tick even when
    # the policy immediately backs away. It is below solimp's 1 mm width.
    front = (CHASSIS_X + HALF_SIDE)*yaw.cos() + HALF_SIDE*yaw.sin().abs()
    bx = front + boxes[:, 8, 2] - (.0001 + .0002*u[:, 12])
    by = torch.where(center, .04*(u[:, 14]-.5),
                     side * (boxes[:, 8, 3] + .02 + .06*u[:, 14]))
    upright = torch.where(center, torch.where(u[:, 1] < .5, -.215, .215),
                          by + side*(.08 + .13*u[:, 13]))

    def set_value(column, value):
        column.copy_(torch.where(mask, value, column))

    set_value(task, CONTACT_START + variant)
    set_value(start[:, 2], yaw)
    length = .95 + .60*u[:, 2]
    set_value(goal[:, 0], length)
    # Retain independent lateral goals and drive randomisation. The outer
    # walls leave room to back up, pivot and detour on the unobstructed side.
    set_value(boxes[:, 2, 0], -.8 - 1.1*u[:, 7])
    set_value(boxes[:, 3, 0], length + .48 + u[:, 8])
    boxes[:, 4:, 4].masked_fill_(mask[:, None], 0.)
    set_value(boxes[:, 8, 0], bx)
    set_value(boxes[:, 8, 1], by)
    boxes[:, 8, 4].masked_fill_(mask, BAR)
    set_value(boxes[:, 9, 0], bx)
    set_value(boxes[:, 9, 1], upright)
    boxes[:, 9, 4].masked_fill_(mask & (u[:, 16] < .7), WALL)
