"""CPU-only checks of the held-out comparison, without a Warp installation."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
import mj_compare as compare
from mj_ppo import Policy


def test_counts_pool_unequal_samples_and_keep_collision_separate():
    def batch(success, recovered, stuck):
        counts = dict(success=success, recovered=recovered, collision=recovered + stuck,
                      stuck=stuck, invalid=0, timeout=0)
        lanes = success + recovered + stuck
        return dict(lanes=lanes, unfinished=0, scenarios={"bar": dict(lanes=lanes, **counts)},
                    **{k + "_count": v for k, v in counts.items()})

    report = compare.aggregate([batch(1, 0, 0), batch(0, 3, 5)])
    assert report["total"] == report["scenarios"]["bar"] == dict(
        lanes=9, success=1, recovered=3, collision=8, stuck=5, invalid=0, timeout=0)
    with pytest.raises(ValueError, match="Incomplete"):
        compare.aggregate([dict(batch(1, 0, 0), unfinished=1)])
    with pytest.raises(ValueError, match="Scenario"):
        compare.aggregate([dict(batch(1, 0, 0), scenarios={})])


def test_cli_reuses_seeds_and_separates_start_distributions(monkeypatch, tmp_path):
    seen = []

    class Toy:
        scenario_names = ("open", "contact")

        def __init__(self, n, device, seed, evidence, focus, contact_fraction):
            assert (device, seed, focus) == ("cpu", 1728, 0.)
            self.task = torch.full((n,), int(contact_fraction))
            self.obs = torch.zeros(n, 113 if evidence else 105)

        def reset(self, seed):
            seen.append((self.obs.shape[1], self.task[0].item(), seed))
            return self.obs

        def step(self, action):
            done = torch.ones_like(self.task, dtype=torch.bool)
            hit = self.task.bool()
            return self.obs, action[:, 0], done, dict(success=~hit, collision=hit, recovered=hit)

    monkeypatch.setitem(sys.modules, "mj_gpu", SimpleNamespace(Navigation=Toy, MAX_STEPS=1))
    models = []
    for dim in (105, 113):
        path = tmp_path / f"{dim}.pt"
        torch.save(dict(model=Policy(dim * 2, 8).state_dict(), obs_dim=dim, steps=50,
                        update=5, config=dict(history=2, hidden=8)), path)
        models.append(str(path))
    out = tmp_path / "report.json"
    args = [*models, "--device", "cpu", "--envs", "4", "--output", str(out)]
    compare.main(args)
    data = json.loads(out.read_text())
    assert data["seeds"] == [912708, 912709, 912710, 912711]
    assert seen == [(dim, contact, seed + 1_000_003) for dim in (105, 113)
                    for contact in (0, 1) for seed in data["seeds"]]
    assert len(data["models"]) == 2
    for model in data["models"]:
        assert model["original"]["total"]["success"] == 16
        assert list(model["original"]["scenarios"]) == ["open"]
        counts = model["contact"]["scenarios"]["contact"]
        assert counts["lanes"] == counts["recovered"] == counts["collision"] == 16
        assert counts["success"] == 0
    with pytest.raises(SystemExit):
        compare.main(args)
    assert json.loads(out.read_text()) == data
