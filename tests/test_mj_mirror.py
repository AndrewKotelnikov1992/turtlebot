"""Symmetry checks on the real scene generator and asynchronous reset bank."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from mj_contact import CONTACT_SCENARIOS, CONTACT_START, apply_contact_layouts
from mj_gpu import SCENARIOS, layouts
from mj_gpu_lidar import contacts, scan
from mj_mirror import mirror_pairs, PairCursor


def examples(n, seed, device="cpu"):
    u = torch.rand(n, 23, generator=torch.Generator().manual_seed(seed)).to(device)
    i = torch.arange(n, device=device) % (len(SCENARIOS) + len(CONTACT_SCENARIOS))
    u[:, 0] = ((i % len(SCENARIOS)) + .5) / len(SCENARIOS)
    batch = layouts(u)
    u[:, 11] = (i - CONTACT_START + .5) / len(CONTACT_SCENARIOS)
    apply_contact_layouts(u, *batch, i >= CONTACT_START)
    return batch


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_reflection_preserves_shape_and_swaps_wheels_and_sensors(device):
    batch = examples(26, 81, device)
    start, goal, boxes, drive, task = paired = mirror_pairs(batch)
    for source, output in zip(batch, paired):
        assert torch.equal(source, output[::2])
    assert task[1:26:2].tolist() == [*range(10), 11, 10, 12]
    for data, flipped in ((start, [1, 2]), (goal, [1]), (boxes, [1]), (drive, [4])):
        expected = data[::2].clone()
        expected[..., flipped] *= -1
        assert torch.equal(data[1::2], expected)
    hits = contacts(start, boxes)
    assert torch.equal(hits[::2], hits[1::2])
    assert torch.equal(hits.any(1), task >= CONTACT_START)
    # Beam zero is -pi, so reflection fixes it and reverses the other beams.
    rays = scan(start, boxes, mirror_dropout=0., mirror_reflect=0.)
    opposite = -torch.arange(rays.shape[1], device=device) % rays.shape[1]
    torch.testing.assert_close(rays[::2], rays[1::2, opposite], atol=1e-4, rtol=1e-5)


def test_pair_order_is_reproducible_without_reordering_the_source():
    batch = examples(128, 83)
    rng = torch.Generator()
    before = torch.get_rng_state()
    a = mirror_pairs(batch, rng.manual_seed(42))
    b = mirror_pairs(batch, rng.manual_seed(42))
    assert torch.equal(torch.get_rng_state(), before)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    original_first = a[1][::2, 1] == batch[1][:, 1]
    assert original_first.any() and not original_first.all()
    for x, y in zip(a, batch):
        assert torch.equal(x[::2][original_first], y[original_first])
        assert torch.equal(x[1::2][~original_first], y[~original_first])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_partial_resets_keep_pairs_across_wrap_and_multiple_bank_replacements(device):
    cursor = PairCursor(device)
    rng = torch.Generator(device=device).manual_seed(7)
    consumed = []
    for i, mask in enumerate(([1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 1],
                              [1, 1, 1, 1], [1, 0, 1, 1], [0, 1, 1, 0])):
        if i != 3:
            sides = tuple(v[10:12] for v in examples(13, 100+i, device))
            bank = mirror_pairs(sides, rng)
        done = torch.tensor(mask, dtype=torch.bool, device=device)
        replacements = cursor.take(bank, done)
        assert all(len(t) == len(done) for t in replacements)
        consumed.append(tuple(v[done] for v in replacements))
    stream = tuple(torch.cat(v) for v in zip(*consumed))
    expected = mirror_pairs(tuple(v[::2] for v in stream))
    for actual, paired in zip(stream, expected):
        assert torch.equal(actual, paired)
    assert (stream[-1] == CONTACT_START).sum() == (stream[-1] == CONTACT_START + 1).sum() == 6
    assert stream[1][::2, 0].unique().numel() >= 4
    with pytest.raises(ValueError):
        cursor.take(examples(3, 5, device), done)
