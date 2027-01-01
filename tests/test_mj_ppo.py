"""Small CPU-only contract checks for the optional, offline PPO trainer."""
import json
from pathlib import Path
import sys
import time

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
import mj_ppo as ppo


class Toy:
    """Lane zero always completes, other lanes time out later."""
    def __init__(self, num_envs, device, seed, offset=0.):
        self.index = torch.arange(num_envs, device=device)
        self.t = torch.zeros_like(self.index)
        self.offset = offset
        self.seed = seed

    def obs(self):
        return torch.stack((self.t.float() / 4, self.index.float() / 4 + self.offset), dim=1)

    def reset(self, seed=None):
        self.t.zero_()
        if seed is not None:
            self.seed = seed
        return self.obs()

    def step(self, action):
        assert action.shape == (len(self.t), 2)
        assert action.isfinite().all() and (action.abs() <= 1.).all()
        self.t += 1
        done = self.t >= self.index + 1
        success = (self.index == 0) & done
        self.t[done] = 0
        return self.obs(), 1 + action[:, 0], done, dict(
            success=success, collision=~success & done, timeout=done & False,
            distance=self.t.float(), shield=self.index == 0, progress=action[:, 0])


def options(tmp_path, *extra):
    return ppo.parse(["--env", __name__ + ":Toy", "--device", "cpu",
                      "--output", str(tmp_path), "--envs", "4", "--epochs", "2",
                      "--minibatch", "8", "--horizon", "4", "--hidden", "16",
                      "--updates", "2", "--eval-every", "1", "--log-every", "1",
                      "--eval-envs", "4", "--eval-steps", "4", *extra])


def metrics(folder):
    return [json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()]


def test_history_discards_previous_episode_observation():
    history = torch.arange(12).reshape(2, 6)
    obs = torch.tensor([[42, 43], [44, 45]])
    updated = ppo.history_step(history, obs, torch.tensor([True, False]))
    assert updated.tolist() == [[42, 43, 42, 43, 42, 43], [8, 9, 10, 11, 44, 45]]
    assert torch.equal(ppo.history_step(history[:, :2], obs, torch.tensor([True, False])), obs)


def test_gae_cuts_both_bootstrap_and_trace_at_each_terminal():
    rewards = torch.tensor([[1., 1.], [1., 1.], [3., 3.]])
    done = torch.tensor([[False, True], [True, False], [False, True]])
    adv = ppo.advantages(rewards, torch.ones_like(rewards), done, torch.tensor([10., 10.]), 1., 1.)
    assert adv.tolist() == [[1., 0.], [0., 3.], [12., 2.]]


def test_pre_squash_log_probability_is_reproducible_even_at_extremes():
    policy = ppo.Policy(4, 8)
    obs = torch.zeros(3, 4)
    for latent in (None, torch.full((3, 2), 20.)):
        x, lp, v, entropy = policy.sample(obs, latent)
        _, lp2, _, _ = policy.sample(obs, x)
        assert torch.equal(lp, lp2) and torch.isfinite(lp).all()
        assert lp.shape == v.shape == (3,) and entropy.ndim == 0
        assert (policy(obs).abs() <= 1.).all()


def test_escape_branch_uses_latest_sensor_frame_and_can_be_replayed(tmp_path):
    source = ppo.Policy(113 * 3, 16)
    seed = tmp_path / "old.pt"
    config = dict(hidden=16, history=3)
    torch.save(dict(model=source.state_dict(), obs_dim=113, config=config), seed)
    policy = ppo.Policy(113 * 3, 16, escape_head=True)
    ppo.warm_start(policy, seed, 113, 3, 16)
    history = torch.zeros(3, 113 * 3)
    history[0, -115] = 1.  # stale evidence from a previous frame
    history[1, -2] = .4
    history[2, -2] = .9
    torch.testing.assert_close(policy(history)[:2], source(history)[:2])
    assert policy(history)[2, 0] < -.8
    sample, lp, _, entropy = policy.sample(history)
    torch.testing.assert_close(policy.sample(history, sample)[1], lp)
    assert entropy.ndim == 0
    policy(history).sum().backward()
    assert policy.escape[-1].weight.grad.abs().sum() > 0
    assert policy.actor[-1].weight.grad.abs().sum() > 0
    loaded = ppo.load_policy(dict(model=policy.state_dict(), obs_dim=113,
                                  config=dict(config, escape_head=True)))
    torch.testing.assert_close(loaded(history), policy(history))


def test_detour_warm_start_preserves_trained_escape_and_history(tmp_path):
    source = ppo.Policy(113 * 3, 16, escape_head=True)
    with torch.no_grad():
        source.escape[-1].bias.copy_(torch.tensor([-.55, .81]))
    seed = tmp_path / "escape.pt"
    torch.save(dict(model=source.state_dict(), obs_dim=113,
                    config=dict(hidden=16, history=3, escape_head=True)), seed)
    policy = ppo.Policy(129 * 3, 16, escape_head=True, frame_dim=129)
    ppo.warm_start(policy, seed, 129, 3, 16)
    frames = torch.randn(4, 3, 113)
    frames[:, -1, 111] = torch.tensor([0., .44, .45, 1.])
    extra = torch.randn(4, 3, 16)
    extra[:, -1, -2] = torch.tensor([1., 1., 0., 0.])
    padded = torch.cat((frames, extra), dim=2).flatten(1)
    original = frames.flatten(1)
    torch.testing.assert_close(policy.distribution(padded), source.distribution(original))
    torch.testing.assert_close(policy.critic(padded), source.critic(original))


def test_eval_counts_one_episode_per_lane_and_includes_unfinished(tmp_path):
    policy = ppo.Policy(6, 8)
    for param in policy.parameters():
        param.data.zero_()
    env = Toy(4, "cpu", 0)
    args = options(tmp_path, "--eval-steps", "2")
    result = ppo.evaluate(policy, env, args, lambda: False)
    assert result["episodes"] == 2 and result["unfinished"] == 2
    assert result["success"] == result["collision"] == .25
    assert result["return"] == 1.75
    assert env.seed != args.seed
    assert ppo.evaluate(policy, env, args, lambda: True) is None


def test_train_atomic_resume_and_deterministic_fresh_run(tmp_path):
    for name in ("a", "b"):
        ppo.train(options(tmp_path / name))
    a, b = tmp_path / "a", tmp_path / "b"
    first = torch.load(a / "latest.pt", weights_only=True)
    again = torch.load(b / "latest.pt", weights_only=True)
    assert first["update"] == 2 and first["steps"] == 32
    assert first["optimizer"]["state"]
    assert all(torch.equal(value, again["model"][key]) for key, value in first["model"].items())
    assert (a / "best.pt").is_file() and not list(a.glob("*.tmp"))
    ev = [row for row in metrics(a) if row["event"] == "eval"]
    assert all(row["success"] == .25 and row["collision"] == .75 for row in ev) and len(ev) == 2
    assert all(row["shield"] == .25 for row in metrics(a) if row["event"] == "train")
    with pytest.raises(FileExistsError):
        ppo.train(options(a))
    ppo.train(options(a, "--resume", str(a / "latest.pt"), "--updates", "3"))
    resumed = torch.load(a / "latest.pt", weights_only=True)
    assert resumed["steps"] == 48 and resumed["update"] == 3
    assert resumed["optimizer"]["state"][0]["step"] > first["optimizer"]["state"][0]["step"]
    assert metrics(a)[-1]["reason"] == "updates"


def test_deadline_and_stop_file(tmp_path):
    with ppo.stop_condition(tmp_path, time.monotonic() - 1) as stop:
        assert stop() == "deadline"
    (tmp_path / "STOP").touch()
    with ppo.stop_condition(tmp_path, time.monotonic()+3600) as stop:
        assert stop() == "STOP"
    with pytest.raises(RuntimeError, match="STOP"):
        ppo.train(options(tmp_path))


@pytest.mark.parametrize("flag,value", [
    ("--hours", "nan"), ("--eval-every", "-1"), ("--horizon", "0"), ("--env-json", "[]"),
])
def test_bad_arguments(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        options(tmp_path, flag, value)


def test_terminal_counts_mask_other_lanes_and_keep_clean_success_distinct():
    stats = ppo.Episodes(4, "cpu")
    done = torch.tensor([True, True, True, False])
    info = dict(success=torch.tensor([True, False, False, True]),
                recovered=torch.tensor([False, True, False, True]),
                collision=torch.tensor([False, True, False, True]),
                invalid=torch.tensor([False, False, True, True]),
                distance=torch.tensor([.1, .2, float("nan"), 100.]))
    stats.add(torch.ones(4), done, info)
    r = stats.summary()
    assert r["episodes"] == 3 and r["distance"] == pytest.approx(.15)
    for k in ("success", "recovered", "collision", "invalid"):
        assert r[k + "_count"] == 1 and r[k] == 1 / 3
    assert stats.summary()["episodes"] == 0
    stats.add(torch.ones(4), done, info)
    e = stats.summary(lanes=4)
    for k in ("success", "recovered", "collision", "invalid"):
        assert e[k + "_count"] == 1 and e[k] == .25


def test_prefer_clean_success_and_reject_invalid_tiebreak():
    def score(success, invalid, collision, recovered, reward):
        return ppo.selection_score(dict(success=success, invalid=invalid, collision=collision,
                                        recovered=recovered, **{"return": reward}))
    assert score(.8, 0., .1, 0., 1.) > score(.7, 0., 0., .3, 5.)
    assert score(.8, 0., .1, 0., 1.) > score(.8, .1, .1, 0., 8.)
    assert score(.8, 0., .1, .1, 1.) > score(.8, 0., .1, 0., 3.)


def test_escape_score_protects_original_routes_and_rewards_both_sides():
    reference = dict(success=.84, reached=.87, collision=.12)

    def score(counts, **changes):
        contact = dict(unfinished=0, invalid=0., timeout=0., lanes=300, collision_count=300,
                       scenarios={i: dict(lanes=100, recovered=n) for i, n in enumerate(counts)})
        row = dict(success=.84, recovered=.03, collision=.12, timeout=.03,
                   invalid=0., unfinished=0, contact=contact)
        row.update(changes)
        return ppo.escape_score(row, reference)

    baseline = score([0, 15, 0])
    assert score([5, 5, 5]) > baseline
    assert score([0, 15, 0], timeout=.02) > baseline
    for changes in (dict(success=.82), dict(recovered=.01), dict(collision=.15), dict(invalid=.01)):
        assert score([100]*3, **changes) < baseline
    with pytest.raises(ValueError):
        score([5, 5, 5], unfinished=1)


def test_resume_preserves_newer_best_after_interrupted_checkpoint_pair(tmp_path):
    ppo.train(options(tmp_path, "--updates", "1"))
    best = tmp_path / "best.pt"
    previous = torch.load(best, weights_only=True)
    # Simulate another improvement and process death between the two renames.
    previous["best"] = (1., 0., 0., 0., 7.)
    previous["update"] = 2
    ppo.checkpoint(best, previous)
    before = best.read_bytes()
    latest = tmp_path / "latest.pt"
    ppo.train(options(tmp_path, "--resume", str(latest)))
    assert best.read_bytes() == before
    assert torch.load(latest, weights_only=True)["best"] == previous["best"]
    assert not [r for r in metrics(tmp_path) if r["event"] == "eval"][-1]["improved"]


def test_legacy_and_detached_checkpoint(tmp_path):
    source, out = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    latest = source / "latest.pt"
    assert ppo.restore_best(latest, out) is None
    ppo.checkpoint(source / "best.pt", {"best": (.75, -.25, 4.)})
    assert ppo.restore_best(latest, out) == (.75, 0., -.25, 0., 4.)
    assert (out / "best.pt").is_file()


class ExtendedToy(Toy):
    scenario_names = ("even", "odd")

    def reset(self, seed=None):
        self.task = self.index % 2
        return super().reset(seed=seed)

    def obs(self):
        return torch.cat((super().obs(), self.index.float()[:, None]), dim=1)


@pytest.mark.parametrize("extra", [0, 3])
def test_warm_start_preserves_every_frame_of_actor_and_critic(tmp_path, extra):
    old = ppo.Policy(3 * 2, 16)
    path = tmp_path / "best.pt"
    ppo.checkpoint(path, dict(model=old.state_dict(), obs_dim=2,
                              config=dict(hidden=16, history=3)))
    new = ppo.Policy(3 * (2 + extra), 16)
    ppo.warm_start(new, path, 2 + extra, 3, 16)
    frames = torch.randn(4, 3, 2)
    extended = torch.cat((frames, torch.randn(4, 3, extra)), 2)
    for name in ("actor", "critic"):
        a, b = getattr(old, name), getattr(new, name)
        torch.testing.assert_close(a(frames.flatten(1)), b(extended.flatten(1)))
        assert b[0].weight.reshape(16, 3, 2+extra)[:, :, 2:].count_nonzero() == 0
    assert torch.equal(old.log_std, new.log_std)
    for args in ((1, 3, 16), (2, 2, 16), (2, 3, 32)):
        with pytest.raises(ValueError):
            ppo.warm_start(new, path, *args)


def test_warm_start_new_optimizer_and_reproducible_initial_evaluation(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    ppo.train(options(source))
    init = source / "best.pt"
    old = torch.load(init, weights_only=True)
    assert old["optimizer"]["state"]
    ppo.train(options(target, "--init-from", str(init), "--eval-before",
                      "--eval-every", "0", "--env", __name__ + ":ExtendedToy",
                      "--updates", "1", "--lr", ".0001"))
    new = torch.load(target / "best.pt", weights_only=True)
    assert new["steps"] == new["update"] == 0
    assert new["obs_dim"] == 3 and new["optimizer"]["state"] == {}
    assert new["optimizer"]["param_groups"][0]["lr"] == .0001
    assert torch.equal(new["model"]["log_std"], old["model"]["log_std"])
    assert torch.load(target / "latest.pt", weights_only=True)["update"] == 1
    first = metrics(target)[1]
    reference = next(row for row in metrics(source)
                     if row["event"] == "eval" and row["update"] == old["update"])
    assert first["event"] == "eval" and first["steps"] == first["update"] == 0
    assert first["improved"] and first["return"] == pytest.approx(reference["return"])
    assert first["scenarios"]["even"]["success"] == 1
    assert first["scenarios"]["odd"]["collision"] == 2
    assert first["scenarios"]["even"]["invalid"] == 0
    with pytest.raises(SystemExit):
        options(target, "--init-from", str(init), "--resume", str(init))
    with pytest.raises(FileExistsError):
        ppo.train(options(source, "--init-from", str(init)))


def test_eval_before_competes_against_later_models_and_respects_deadline(tmp_path, monkeypatch):
    outcomes = iter((1., 0., .5))

    def fixed_eval(policy, env, args, stop):
        return dict(success=next(outcomes), invalid=0., collision=0., recovered=0.,
                    **{"return": 1.})

    monkeypatch.setattr(ppo, "evaluate", fixed_eval)
    ppo.train(options(tmp_path / "run", "--eval-before"))
    rows = [r for r in metrics(tmp_path / "run") if r["event"] == "eval"]
    assert [(r["update"], r["improved"]) for r in rows] == [(0, True), (1, False), (2, False)]
    assert torch.load(tmp_path / "run/best.pt", weights_only=True)["update"] == 0
    ppo.train(options(tmp_path / "deadline", "--eval-before", "--hours", "1e-12"))
    assert [r["event"] for r in metrics(tmp_path / "deadline")] == ["start", "stop"]
    assert not (tmp_path / "deadline/best.pt").exists()
