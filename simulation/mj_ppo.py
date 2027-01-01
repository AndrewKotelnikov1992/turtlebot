"""Vectorised PPO for offline local navigation. Does not connect to ROS.

Example:
  python simulation/mj_ppo.py --output /tmp/ppo-run --hours 7 --envs 512
  python simulation/mj_ppo.py --output /tmp/ppo-run --resume /tmp/ppo-run/latest.pt
  python simulation/mj_ppo.py --output /tmp/ppo-next --init-from /tmp/ppo-run/best.pt --eval-before

The environment factory accepts num_envs, device and seed. Observations must
be normalised [N,D] tensors. Actions are two normalised controls in [-1,1].
Each step returns observations, reward, done and a dict of per-lane signals.
Terminal lanes auto-reset and return the *new* episode's first observation.
Timeout is a terminal outcome for this finite-horizon task. Resume restores
model, optimiser and counters at a new episode boundary, not simulator state.
An initialisation checkpoint transfers only the model into a fresh run.
Preserve the order and normalisation of the existing per-frame features.
Additional features must be appended to the end of each frame.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import time

import torch
from torch import nn
from mj_detour import EVIDENCE, FRAME


class Policy(nn.Module):
    def __init__(self, inputs, hidden, escape_head=False, frame_dim=EVIDENCE):
        super().__init__()

        def layer(i, o, gain=math.sqrt(2)):
            linear = nn.Linear(i, o)
            nn.init.orthogonal_(linear.weight, gain)
            nn.init.zeros_(linear.bias)
            return linear

        def network(outputs, gain):
            return nn.Sequential(layer(inputs, hidden), nn.Tanh(),
                                 layer(hidden, hidden), nn.Tanh(),
                                 layer(hidden, outputs, gain))

        self.actor = network(2, .01)
        self.critic = network(1, 1.)
        self.log_std = nn.Parameter(torch.full((2,), -.5))
        self.escape = None
        if escape_head:
            if frame_dim not in (EVIDENCE, FRAME) or inputs % frame_dim:
                raise ValueError("The escape actor needs wheel evidence")
            self.frame_dim = frame_dim
            # The old actor can saturate at +14 before tanh. Even unit noise
            # will almost never sample a reverse in such states. Initialise
            # a separate trainable response, active only on sensor evidence.
            self.escape = nn.Sequential(layer(inputs, 64), nn.Tanh(), layer(64, 2, .01))
            nn.init.constant_(self.escape[-1].bias[:1], -1.9)
            self.escape_log_std = nn.Parameter(torch.tensor([-.55, -1.]))

    def distribution(self, history):
        mean = self.actor(history)
        log_std = self.log_std
        if self.escape is not None:
            # Last frame's short-lived evidence latch, never a simulator flag.
            active = history[:, -self.frame_dim:][:, 111:112] >= .45
            mean = torch.where(active, self.escape(history), mean)
            log_std = torch.where(active, self.escape_log_std, log_std)
        return mean, log_std.clamp(-4., 0.)

    def forward(self, history):
        """Deterministic action used for evaluation."""
        return self.distribution(history)[0].tanh()

    def sample(self, history, latent=None):
        mean, log_std = self.distribution(history)
        std = log_std.exp()
        if latent is None:
            latent = mean + std * torch.randn_like(mean)
        # Re-evaluate the exact pre-tanh samples. The Jacobian of the common
        # squashing transform cancels in the PPO importance ratio.
        noise = (latent - mean) / std
        log_prob = (-.5 * noise.square() - log_std - .5 * math.log(2 * math.pi)).sum(-1)
        entropy = (log_std + .5 * math.log(2 * math.pi * math.e)).sum(-1).mean()
        return latent, log_prob, self.critic(history).squeeze(-1), entropy


def warm_start(policy, path, obs_dim, history, hidden):
    """Load both networks and log_std. New per-frame inputs initially have no effect."""
    source = torch.load(path, map_location="cpu", weights_only=True)
    old_dim, config = source["obs_dim"], source["config"]
    if config["history"] != history or config["hidden"] != hidden:
        raise ValueError("Warm start requires matching history length and hidden width")
    if old_dim < 1 or old_dim > obs_dim:
        raise ValueError("Warm start cannot remove observation features")
    weights = source["model"]
    if not all(torch.isfinite(tensor).all() for tensor in weights.values()):
        raise ValueError("Nonfinite initial model weights")
    if old_dim != obs_dim:
        for key in ("actor.0.weight", "critic.0.weight", "escape.0.weight"):
            if key not in weights:
                continue
            original = weights[key]
            width = 64 if key.startswith("escape") else hidden
            if original.shape != (width, history * old_dim):
                raise ValueError(f"Inconsistent input shape for {key}")
            expanded = original.new_zeros(width, history, obs_dim)
            expanded[:, :, :old_dim] = original.reshape(width, history, old_dim)
            weights[key] = expanded.flatten(1)
    if policy.escape is not None and not config.get("escape_head"):
        weights.update({k: v for k, v in policy.state_dict().items() if k.startswith("escape")})
    policy.load_state_dict(weights)


def load_policy(state):
    """Reconstruct either generation of the actor for CPU and GPU replay."""
    config = state["config"]
    policy = Policy(state["obs_dim"] * config["history"], config["hidden"],
                    config.get("escape_head", False), state["obs_dim"])
    policy.load_state_dict(state["model"])
    return policy.eval()


def history_step(history, obs, done):
    """Clear the entire stack on auto-reset so observations cannot cross episodes."""
    if history.shape[1] == obs.shape[1]:
        return obs
    shifted = torch.cat((history[:, obs.shape[1]:], obs), dim=1)
    return torch.where(done[:, None], obs.repeat(1, history.shape[1] // obs.shape[1]), shifted)


def advantages(rewards, values, done, bootstrap, gamma, gae_lambda):
    adv = torch.empty_like(rewards)
    tail = torch.zeros_like(bootstrap)
    for t in reversed(range(len(rewards))):
        discount = gamma * (~done[t]).float()
        tail = rewards[t] - values[t] + discount * (bootstrap + gae_lambda * tail)
        adv[t] = tail
        bootstrap = values[t]
    return adv


DIAGNOSTICS = ("recontact", "retried", "switched", "retry_arrival", "false_detour")
OUTCOMES = ("success", "recovered", "collision", "timeout", "stuck", "invalid", *DIAGNOSTICS)


class Episodes:
    """Summarise finished episodes without per-step device synchronisation."""
    def __init__(self, n, device):
        self.returns = torch.zeros(n, device=device)
        self.lengths = torch.zeros_like(self.returns)
        self.totals = defaultdict(lambda: torch.zeros((), device=device))

    def add(self, reward, done, info):
        self.returns.add_(reward)
        self.lengths.add_(1)
        self.totals["episodes"] += done.sum()
        for key, value in (("return", self.returns), ("length", self.lengths)):
            self.totals[key] += (value * done).sum()
        for key in OUTCOMES:
            if key in info:
                self.totals[key] += (info[key].reshape_as(done).bool() & done).sum()
        if "distance" in info:
            distance = info["distance"].reshape_as(done)
            valid = done & torch.isfinite(distance)
            self.totals["distance"] += torch.where(valid, distance, 0.).sum()
            self.totals["distance_n"] += valid.sum()
        self.returns.masked_fill_(done, 0.)
        self.lengths.masked_fill_(done, 0.)

    def summary(self, lanes=None):
        sums = dict(zip(self.totals, torch.stack(list(self.totals.values())).tolist())) if self.totals else {}
        self.totals.clear()
        count = int(sums.get("episodes", 0))
        result = {"episodes": count}
        # Training reports per finished episode, evaluation per starting lane.
        denominator = count if lanes is None else lanes
        for key in OUTCOMES:
            value = int(sums.get(key, 0))
            result[key + "_count"] = value
            if denominator:
                result[key] = value / denominator
        if count:
            for key in ("return", "length"):
                result[key] = sums[key] / count
        if sums.get("distance_n"):
            result["distance"] = sums["distance"] / sums["distance_n"]
        return result


@torch.no_grad()
def evaluate(policy, env, args, stop):
    """Score only the first episode per lane, including any unfinished lanes."""
    seed = args.seed + 1_000_003
    obs = env.reset(seed=seed) if "seed" in inspect.signature(env.reset).parameters else env.reset()
    history = obs.repeat(1, args.history)
    active = torch.ones(len(obs), dtype=torch.bool, device=obs.device)
    stats = Episodes(len(obs), obs.device)
    names = getattr(env, "scenario_names", ())
    if names:
        # Keep the original scenario labels even when a lane auto-resets.
        groups = env.task.clone()
        breakdown = torch.zeros(len(obs), len(OUTCOMES), device=obs.device)
    for i in range(args.eval_steps):
        if stop():
            return None
        obs, reward, done, info = env.step(policy(history))
        done = done.reshape(-1).bool()
        finished = done & active
        stats.add(reward.reshape(-1) * active, finished, info)
        if names:
            breakdown += torch.stack([info[key].reshape_as(done).bool() & finished
                                      if key in info else torch.zeros_like(done)
                                      for key in OUTCOMES], dim=1)
        active = active & ~done
        history = history_step(history, obs, done)
        if i % 16 == 15 and not active.any().item():
            break
    n = len(obs)
    result = stats.summary(lanes=n)
    # Unfinished episodes are failures. Avoid rewarding early termination
    # by comparing per-lane return over the same bank of initial conditions.
    completed = result["episodes"]
    result["return"] = (result.get("return", 0.) * completed + stats.returns.sum().item()) / n
    result["unfinished"] = n - completed
    result["lanes"] = n
    if names:
        membership = groups[:, None] == torch.arange(len(names), device=obs.device)
        counts = torch.cat((torch.ones_like(breakdown[:, :1]), breakdown), 1)
        rows = (membership.float().T @ counts).int().tolist()
        result["scenarios"] = {name: dict(zip(("lanes", *OUTCOMES), row))
                               for name, row in zip(names, rows)}
    return result


def optimise(policy, optimizer, data, bootstrap, args, stop):
    history, latent, log_prob, values, rewards, dones = data
    adv = advantages(rewards, values, dones, bootstrap, args.gamma, args.gae_lambda)
    targets = (adv + values).flatten()
    adv = ((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)).flatten()
    flat = history.flatten(0, 1)
    latents, old = latent.flatten(0, 1), log_prob.flatten()
    stats = []
    for _ in range(args.epochs):
        order = torch.randperm(len(flat), device=flat.device)
        epoch_kl = []
        for indices in order.split(args.minibatch):
            if stop():
                # Already completed minibatches have changed the optimizer.
                # Count this rollout if at least one valid step was applied.
                break
            _, lp, v, entropy = policy.sample(flat[indices], latents[indices])
            log_ratio = lp - old[indices]
            ratio = log_ratio.exp()
            gain = adv[indices]
            objective = torch.minimum(gain * ratio, gain * ratio.clamp(1-args.clip, 1+args.clip))
            actor_loss = -objective.mean()
            value_loss = .5 * (v - targets[indices]).square().mean()
            loss = actor_loss + args.value_coef * value_loss - args.entropy * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - log_ratio).mean()
                epoch_kl.append(kl)
                stats.append(torch.stack([actor_loss, value_loss, entropy, kl, grad]))
        if not epoch_kl or stop() or torch.stack(epoch_kl).mean().item() > args.target_kl:
            break
    if not stats:
        return None
    means = torch.stack(stats).mean(0).tolist()
    if not all(map(math.isfinite, means)):
        raise FloatingPointError("Nonfinite update; previous checkpoint preserved")
    return dict(zip(("policy_loss", "value_loss", "latent_entropy", "kl", "grad_norm"), means))


def selection_score(result):
    # The environment already excludes recoveries from clean success.
    return (result["success"], -result["invalid"], -result["collision"],
            result["recovered"], result["return"])


def escape_score(result, reference):
    """Keep normal navigation close to the seed while improving forced contacts."""
    contact = result["contact"]
    if result["unfinished"] or contact["unfinished"]:
        raise ValueError("Both escape validation suites must finish every lane")
    rates = [row["recovered"] / row["lanes"] for row in contact["scenarios"].values()
             if row["lanes"]]
    if len(rates) != 3 or contact["collision_count"] != contact["lanes"]:
        raise ValueError("Expected three physical contact starts with every lane in contact")
    reached = result["success"] + result["recovered"]
    eligible = (result["success"] >= reference["success"] - .01 and
                reached >= reference["reached"] - .01 and
                result["collision"] <= reference["collision"] + .015)
    # Forced contacts have no clean arrivals by construction. Include the
    # weakest side so learning only one turn direction is less attractive.
    escape = .75 * sum(rates) / len(rates) + .25 * min(rates)
    merit = (result["success"] + .70 * result["recovered"] - .15 * result["collision"]
             - .25 * result["timeout"] + .18 * escape - .04 * contact["timeout"])
    merit -= .04 * contact.get("recontact", 0.) + .10 * result.get("false_detour", 0.)
    return (-(result["invalid"] + contact["invalid"]), int(eligible), merit,
            result["success"], -result["collision"])


def checkpoint(output, state):
    temp = output.with_suffix(".tmp")
    with temp.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, output)


def restore_best(resume, out):
    """The durable best file wins even if latest.pt predates its atomic rename."""
    destination = out / "best.pt"
    source = destination if destination.is_file() else Path(resume).with_name("best.pt")
    if not source.is_file():
        # A detached latest.pt may mention a model we don't have. Allow a new best.
        return None
    state = torch.load(source, map_location="cpu", weights_only=True)
    score = state["best"]
    if score is not None and len(score) == 3:
        # Legacy checkpoints had no invalid/recovered metrics.
        score = (score[0], 0., score[1], 0., score[2])
    if source != destination:
        checkpoint(destination, state)
    return score


@contextmanager
def stop_condition(output, deadline):
    reason = None
    next_check = 0.

    def request(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name

    def stop():
        nonlocal reason, next_check
        now = time.monotonic()
        if reason is None and now >= deadline:
            reason = "deadline"
        if reason is None and now >= next_check:
            next_check = now + .5
            if (output / "STOP").exists():
                reason = "STOP"
        return reason

    handlers = {s: signal.signal(s, request) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield stop
    finally:
        for sig, old in handlers.items():
            signal.signal(sig, old)


def train(args):
    started = time.monotonic()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.init_from and any((out / name).exists() for name in ("best.pt", "latest.pt", "metrics.jsonl")):
        raise FileExistsError("--init-from requires a fresh output directory")
    if (out / "config.json").exists() and not args.resume:
        raise FileExistsError("Choose a fresh output directory or use --resume")
    if (out / "STOP").exists():
        raise RuntimeError("Output directory contains a STOP file")
    config = vars(args)
    if not (out / "config.json").exists():
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    module, name = args.env.split(":", 1)
    factory = getattr(importlib.import_module(module), name)
    device = torch.device(args.device)
    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    reference = saved.get("reference") if saved else None
    if saved and saved["config"].get("contact_eval_envs", 0) != args.contact_eval_envs:
        raise ValueError("Cannot change the validation suite when resuming")
    if saved and saved["config"]["env_json"] != args.env_json:
        raise ValueError("Cannot change training sensors or scenarios when resuming")
    update = saved["update"] if saved else 0
    steps = saved["steps"] if saved else 0
    best = restore_best(args.resume, out) if saved else None
    env = factory(num_envs=args.envs, device=args.device, seed=args.seed + update, **args.env_json)
    obs = env.reset()
    if obs.ndim != 2 or len(obs) != args.envs or not torch.isfinite(obs).all():
        raise ValueError("Expected finite [num_envs, obs_dim] observations")
    history = obs.repeat(1, args.history)
    inputs = history.shape[1]
    policy = Policy(inputs, args.hidden, args.escape_head, obs.shape[1]).to(device)
    if args.init_from:
        warm_start(policy, args.init_from, obs.shape[1], args.history, args.hidden)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    if saved:
        if saved["obs_dim"] != obs.shape[1] or saved["config"]["history"] != args.history:
            raise ValueError("Observation shape or history differs from checkpoint")
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved
    start_steps = steps
    eval_env = contact_env = None
    shape = (args.horizon, args.envs)
    data = (torch.empty(*shape, inputs, device=device),
            torch.empty(*shape, 2, device=device),
            *(torch.empty(shape, device=device) for _ in range(3)),
            torch.empty(shape, device=device, dtype=torch.bool))
    episodes = Episodes(args.envs, device)
    rollouts = torch.zeros(4, device=device)

    def report(event, **details):
        elapsed = time.monotonic() - started
        row = dict(event=event, time=time.time(), update=update, steps=steps,
                   elapsed_s=round(elapsed, 2), steps_per_s=round((steps-start_steps)/max(.001, elapsed)),
                   **details)
        line = json.dumps(row, allow_nan=False)
        with (out / "metrics.jsonl").open("a") as log:
            print(line, file=log)
        print(line, flush=True)

    def save(filename):
        checkpoint(out / filename, dict(version=2, config=config, obs_dim=obs.shape[1],
                                       update=update, steps=steps, best=best, reference=reference,
                                       model=policy.state_dict(), optimizer=optimizer.state_dict(),
                                       rng=torch.get_rng_state(),
                                       cuda_rng=torch.cuda.get_rng_state(device)
                                       if device.type == "cuda" else None))

    def run_eval(stop):
        nonlocal eval_env, contact_env, best, reference
        options = {**args.env_json, **args.eval_env_json}
        if args.contact_eval_envs:
            # Use the original strict contact limit, including on forced starts.
            options.update(focus=0., contact_fraction=0., recovery=False, mirror=False,
                           retry_trials=False, retry_mix=False)
        if eval_env is None:
            eval_env = factory(num_envs=args.eval_envs, device=args.device,
                               seed=args.seed + 1_000_003, **options)
        result = evaluate(policy, eval_env, args, stop)
        if result is None:
            return
        if args.contact_eval_envs:
            if contact_env is None:
                options["contact_fraction"] = 1.
                contact_env = factory(num_envs=args.contact_eval_envs, device=args.device,
                                      seed=args.seed + 1_000_003, **options)
            contact = evaluate(policy, contact_env, args, stop)
            if contact is None:
                return
            result["contact"] = contact
            if reference is None:
                reference = dict(success=result["success"], collision=result["collision"],
                                 reached=result["success"] + result["recovered"])
            score = escape_score(result, reference)
            result["eligible"] = bool(score[1] and score[0] == 0.)
            result["merit"] = score[2]
        else:
            score = selection_score(result)
        if not all(map(math.isfinite, score)):
            raise FloatingPointError("Nonfinite evaluation; best checkpoint preserved")
        improved = best is None or score > best
        if improved:
            best = score
            save("best.pt")
            save("latest.pt")
        report("eval", improved=improved, **result)

    report("start", device=args.device, obs_dim=obs.shape[1], seed=args.seed,
           resumed=bool(args.resume), init_from=args.init_from)
    with stop_condition(out, started + args.hours * 3600) as stop:
        if args.eval_before and not stop():
            run_eval(stop)
        while not stop() and (not args.updates or update < args.updates):
            with torch.no_grad():
                for t in range(args.horizon):
                    if stop():
                        break
                    data[0][t].copy_(history)
                    latent, lp, v, _ = policy.sample(history)
                    obs, reward, done, info = env.step(latent.tanh())
                    reward, done = reward.reshape(-1), done.reshape(-1).bool()
                    history = history_step(history, obs, done)
                    for buffer, item in zip(data[1:], (latent, lp, v, reward, done)):
                        buffer[t].copy_(item)
                    episodes.add(reward, done, info)
                    rollouts[0] += reward.sum()
                    if "shield" in info:
                        rollouts[1] += info["shield"].sum()
                    if "progress" in info:
                        rollouts[2] += info["progress"].sum()
                    rollouts[3] += args.envs
                if stop():
                    break
                bootstrap = policy.critic(history).squeeze(-1)
            losses = optimise(policy, optimizer, data, bootstrap, args, stop)
            if losses is None:
                break
            steps += args.envs * args.horizon
            update += 1
            if update == 1 or update % args.log_every == 0:
                reward_sum, shield, progress, count = rollouts.tolist()
                report("train", reward=reward_sum/count, shield=shield/count, progress=progress/count,
                       **episodes.summary(), **losses)
                rollouts.zero_()
            if update == 1 or update % args.save_every == 0:
                save("latest.pt")
            if args.eval_every and not stop() and (update == 1 or update % args.eval_every == 0):
                run_eval(stop)
        save("latest.pt")
        report("stop", reason=stop() or "updates", best=best)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--resume")
    source.add_argument("--init-from", help="Initial weights only, in a fresh output directory")
    p.add_argument("--eval-before", action="store_true",
                   help="Evaluate and consider the starting model for best.pt before optimisation")
    p.add_argument("--env", default="mj_gpu:make_env")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--env-json", type=json.loads, default={})
    p.add_argument("--eval-env-json", type=json.loads, default={})
    p.add_argument("--contact-eval-envs", type=int, default=0,
                   help="Also validate forced contacts, with the original navigation guardrails")
    p.add_argument("--escape-head", action="store_true",
                   help="Train a separate response for recent wheel/body stall evidence")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hours", type=float, default=7.)
    p.add_argument("--updates", type=int, default=0, help="Cumulative cap, zero uses the deadline only")
    p.add_argument("--eval-every", type=int, default=50, help="Evaluate after update 1 and every N, 0 disables")
    for option, default in (("envs", 512), ("history", 3), ("hidden", 128), ("horizon", 64),
                            ("epochs", 4), ("minibatch", 4096), ("eval-envs", 64),
                            ("eval-steps", 250), ("save-every", 10), ("log-every", 5)):
        p.add_argument("--" + option, type=int, default=default)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=.99)
    p.add_argument("--gae-lambda", type=float, default=.95)
    p.add_argument("--entropy", type=float, default=.002)
    p.add_argument("--value-coef", type=float, default=.5)
    p.add_argument("--clip", type=float, default=.2)
    p.add_argument("--target-kl", type=float, default=.02)
    args = p.parse_args(argv)
    if not math.isfinite(args.hours) or args.hours <= 0 or args.updates < 0 or args.eval_every < 0:
        p.error("Expected positive hours and non-negative updates and eval-every")
    if min(args.envs, args.history, args.hidden, args.horizon, args.epochs, args.minibatch,
           args.eval_envs, args.eval_steps, args.save_every, args.log_every) < 1:
        p.error("Expected positive batch sizes, history, network width, and logging intervals")
    if not (0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and 0 < args.clip < 1
            and 0 < args.lr < math.inf and 0 < args.target_kl < math.inf
            and 0 <= args.entropy < math.inf and 0 <= args.value_coef < math.inf):
        p.error("Invalid learning rate, discount, clipping or objective coefficients")
    if not isinstance(args.env_json, dict) or not isinstance(args.eval_env_json, dict):
        p.error("Environment arguments must be JSON objects")
    if args.contact_eval_envs < 0 or (args.contact_eval_envs and not (args.eval_before or args.resume)):
        p.error("Contact evaluation needs a nonnegative size and a reference via --eval-before or --resume")
    return args


if __name__ == "__main__":
    train(parse())
