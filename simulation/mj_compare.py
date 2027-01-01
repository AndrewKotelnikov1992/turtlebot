"""Compare offline PPO checkpoints on independent original and contact starts.

    python simulation/mj_compare.py old/best.pt new/best.pt --output comparison.json

All counts are episodes. Collision overlaps recovered and failed episodes.
The number reaching the goal is success + recovered.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from mj_ppo import DIAGNOSTICS, evaluate, load_policy
from mj_detour import FRAME


SEEDS = (912708, 912709, 912710, 912711)
TERMINALS = ("success", "recovered", "timeout", "stuck", "invalid")
FIELDS = (*TERMINALS, "collision")


def aggregate(results):
    """Pool integer counts across seeds, checking that every lane was scored."""
    scenarios = defaultdict(Counter)
    total = Counter()
    for result in results:
        counts = Counter(lanes=result["lanes"])
        fields = (*FIELDS, *(k for k in DIAGNOSTICS if k + "_count" in result))
        counts.update({key: result[key + "_count"] for key in fields})
        if result["unfinished"] or sum(counts[k] for k in TERMINALS) != counts["lanes"]:
            raise ValueError("Incomplete evaluation")
        grouped = Counter()
        for name, row in result["scenarios"].items():
            if row["lanes"]:
                values = {k: row[k] for k in ("lanes", *fields)}
                scenarios[name].update(values)
                grouped.update(values)
        if grouped != counts:
            raise ValueError("Scenario counts disagree with evaluation totals")
        total.update(counts)
    return dict(total=total, scenarios=dict(scenarios))


def compare(path, args):
    from mj_gpu import MAX_STEPS, Navigation

    state = torch.load(path, map_location="cpu", weights_only=True)
    dim = state["obs_dim"]
    history = state["config"]["history"]
    if dim not in (105, 113, FRAME) or history < 1:
        raise ValueError(f"Unsupported observation format in {path}")
    model = load_policy(state)
    if not all(torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError(f"Nonfinite weights in {path}")
    model.eval().to(args.device)
    report = dict(checkpoint=str(path), update=state["update"], steps=state["steps"], obs_dim=dim)
    options = {}
    if dim == FRAME:
        options = dict(detour=True, imu=state["config"]["env_json"].get("imu", False))
    suites = [("original", 0.), ("contact", 1.)]
    if args.retry_trials:
        suites.append(("extended", 1.))
    for name, fraction in suites:
        if name == "extended":
            options["retry_trials"] = True
        env = Navigation(args.envs, args.device, seed=1728, evidence=dim > 105,
                         focus=0., contact_fraction=fraction, **options)
        # evaluate applies its own seed offset and scores just the first episode.
        report[name] = aggregate(
            evaluate(model, env, argparse.Namespace(seed=seed, history=history,
                                                     eval_steps=MAX_STEPS*(2 if name == "extended" else 1)),
                     lambda: False)
            for seed in args.seeds)
        del env
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--retry-trials", action="store_true",
                        help="Also report a separate 40 s trial allowing distinct contacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.envs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide a positive number of environments and distinct seeds")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    report = dict(device=args.device, envs=args.envs, seeds=args.seeds,
                  models=[compare(path, args) for path in args.checkpoints])
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
