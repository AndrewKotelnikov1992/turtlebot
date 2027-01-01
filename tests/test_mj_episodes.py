import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
import mj_episodes


@pytest.fixture
def batch(tmp_path, monkeypatch):
    world, records, output = tmp_path / "my map", tmp_path / "batch.jsonl", tmp_path / "out"
    world.mkdir()
    (world / "home.yaml").touch()
    rows = [dict(id=i+7, seed=39, kind="leg",
                 scenario=dict(start=[i, 0, .8], obstacles=[], grip=.85)) for i in range(5)]
    records.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setenv("TB_START", "[10,10,10]")
    monkeypatch.setenv("TB_MJ_DEPS", "/arm")
    calls = []

    def run(cmd, *, env, stdout, stderr, check):
        assert cmd[:4] == ["bash", str(mj_episodes.HARNESS), "mujoco", str(world)]
        assert "TB_START" not in env and env["TB_MJ_DEPS"] == "/arm"
        scene = json.loads(Path(cmd[4]).read_text())
        i = scene["start"][0]
        assert scene == rows[i]["scenario"]
        calls.append(i)
        stderr.write(b"container log")
        status = ("complete", "timeout", "running", "complete", "complete")[i]
        stdout.write(b"technical preface\n")
        stdout.write(json.dumps(dict(result=status, coverage=.98)).encode() + b"\n")
        return subprocess.CompletedProcess(cmd, 0 if i in (0, 4) else 1)

    monkeypatch.setattr(mj_episodes.subprocess, "run", run)
    return [str(world), str(records), str(output)], calls


def test_sequential_failures_and_infrastructure_are_distinct(batch, capsys):
    argv, calls = batch
    assert mj_episodes.main(argv + ["--start", "1", "--count", "4"]) == 1
    assert calls == [1, 2, 3, 4]
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["status"] for r in reports] == ["failed", "infra", "infra", "passed"]
    assert reports[0]["id"] == 8 and reports[0]["result"] == "timeout"
    for r in reports:
        directory = Path(r["directory"])
        assert not directory.stat().st_mode & 0o077
        assert json.loads((directory / "result.json").read_text()) == r
        assert (directory / "ros.log").read_bytes() == b"container log"
        assert (directory / "ros.jsonl").read_bytes().startswith(b"technical")


def test_one_by_default_and_no_overwrite_on_rerun(batch):
    argv, calls = batch
    output = Path(argv[2])
    output.mkdir()
    sentinel = output / "000000"
    sentinel.write_text("keep")
    assert mj_episodes.main(argv) == 0
    assert mj_episodes.main(argv) == 0
    assert calls == [0, 0]
    assert sentinel.read_text() == "keep"
    assert len(list(output.glob("*/result.json"))) == 2


def test_bad_row_and_missing_index_do_not_pass(batch, capsys):
    argv, calls = batch
    records = Path(argv[1])
    records.write_text("bad row\n" + records.read_text())
    assert mj_episodes.main(argv + ["--count", "2"]) == 1
    assert calls == [0]
    assert mj_episodes.main(argv + ["--index", "99"]) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["status"] == "infra"
