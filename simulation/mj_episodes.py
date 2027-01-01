"""Replay selected mj_batch JSONL scenes sequentially in isolated ROS containers."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import tempfile


HARNESS = Path(__file__).resolve().with_name("test.sh")
FAILURES = {"collision", "timeout", "no_continuation", "no_progress", "paused", "incomplete"}


def episode(world, line, index, directory):
    report = dict(index=index, directory=str(directory), status="infra", result=None)
    try:
        record = json.loads(line)
        scene = record["scenario"]
        if (not isinstance(scene, dict) or not isinstance(scene.get("start"), list)
                or len(scene["start"]) != 3):
            raise ValueError("Missing world-frame start [x, y, yaw]")
        json.dumps(record, allow_nan=False)
        report.update({key: record[key] for key in ("id", "seed", "kind")})
        scenario = directory / "scenario.json"
        with scenario.open("x") as stream:
            json.dump(scene, stream, allow_nan=False)
        env = os.environ.copy()
        env.pop("TB_START", None)  # Only the recorded initial pose belongs to this run.
        trace = directory / "ros.jsonl"
        with trace.open("xb") as stdout, (directory / "ros.log").open("xb") as stderr:
            proc = subprocess.run(["bash", str(HARNESS), "mujoco", str(world), str(scenario)],
                                  env=env, stdout=stdout, stderr=stderr, check=False)
        report["returncode"] = proc.returncode
        last = {}
        with trace.open("rb") as stream:
            for raw in stream:
                if raw.lstrip().startswith(b"{"):
                    frame = json.loads(raw)
                    if "result" in frame:
                        last = frame
        json.dumps(last, allow_nan=False)
        for key in ("result", "metres", "coverage", "contacts", "contact_kind", "resumed", "elapsed"):
            if key in last:
                report[key] = last[key]
        if report["result"] == "complete" and proc.returncode == 0:
            report["status"] = "passed"
        elif report["result"] in FAILURES:
            report["status"] = "failed"
        else:
            report["error"] = "No terminal result or harness error. See ros.log"
    except (OSError, KeyError, TypeError, ValueError) as exc:
        report["error"] = str(exc)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_dir", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", "--index", type=int, default=0, help="zero-based record index")
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args(argv)
    if args.start < 0 or args.count < 1:
        parser.error("start must be nonnegative and count positive")
    if not (args.map_dir / "home.yaml").is_file() or not args.records.is_file():
        parser.error("expected a map directory with home.yaml and an mj_batch JSONL file")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    failed = False
    with args.records.open("rb") as stream:
        records = islice((line for line in stream if line.strip()), args.start, None)
        for index in range(args.start, args.start + args.count):
            line = next(records, None)
            if line is None:
                print(json.dumps(dict(index=index, status="infra", result=None, error="No such record")))
                return 1
            # Never use record metadata as paths or reuse an earlier run's files.
            directory = Path(tempfile.mkdtemp(prefix=f"{index:06d}-", dir=args.output)).resolve()
            report = episode(args.map_dir.resolve(), line, index, directory)
            summary = json.dumps(report, separators=(",", ":"), allow_nan=False)
            with (directory / "result.json").open("x") as out:
                out.write(summary + "\n")
            print(summary, flush=True)
            failed |= report["status"] != "passed"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
