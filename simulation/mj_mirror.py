"""Paired training layouts for the differential-drive simulator."""
import torch

from mj_contact import CONTACT_SCENARIOS, CONTACT_START


def mirror_pairs(batch, generator=None):
    """Interleave every layout with its reflection about the world X axis.

    With a generator, independently randomise which member of each pair
    appears first. Do this after selecting hazards and before sensor noise.
    """
    start, goal, boxes, drive, task = (v.repeat_interleave(2, dim=0) for v in batch)
    first = start.new_ones(len(start) // 2)
    if generator is not None:
        first.bernoulli_(.5, generator=generator).mul_(2).sub_(1)
    sign = torch.stack((first, -first), dim=1).flatten()
    start[:, 1:] *= sign[:, None]  # y and yaw
    goal[:, 1] *= sign
    boxes[..., 1] *= sign[:, None]  # preserve half-extents and obstacle kinds
    drive[:, 4] *= sign  # exchange left/right wheel gains
    left = CONTACT_START + CONTACT_SCENARIOS.index("contact_left")
    right = CONTACT_START + CONTACT_SCENARIOS.index("contact_right")
    swap = (sign < 0) & ((task == left) | (task == right))
    return start, goal, boxes, drive, torch.where(swap, left + right - task, task)


class PairCursor:
    """Consume adjacent pairs across asynchronous resets without a GPU sync.

    Rows of the random bank are already independent pairs. Drawing indices
    independently would lose the pairing. Instead walk the bank in order,
    advancing once per *started* episode, never per simulator step.
    """
    def __init__(self, device):
        self.next = torch.zeros((), dtype=torch.long, device=device)
        self.source = self.bank = None

    def take(self, bank, done):
        """Return full-size replacement tensors. Only rows with done=True count."""
        size = len(bank[0])
        if bank is not self.source:
            if not size or size % 2 or (self.bank is not None and size != len(self.bank[0])):
                raise ValueError("Expected fixed, even, nonempty banks of mirrored starts")
            if self.bank is None:
                self.bank = bank
            else:
                # If only the first member has started, retain that pair across
                # bank refreshes (including steps with no completed episodes).
                pair = torch.arange(size, device=done.device) // 2
                keep = (self.next % 2 == 1) & (pair == self.next // 2)
                self.bank = tuple(torch.where(keep.view(size, *([1] * (v.ndim - 1))), old, v)
                                  for old, v in zip(self.bank, bank))
            self.source = bank
        rank = done.cumsum(0)
        index = (self.next + rank - 1) % size
        self.next = (self.next + rank[-1]) % size
        return tuple(v[index] for v in self.bank)
