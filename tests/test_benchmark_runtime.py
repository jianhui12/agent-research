"""运行器回归：并行与串行一致、持久化、异常隔离及续跑。"""
import csv
import json
import os
import sqlite3

import pytest

from dav import benchmark_runtime as runtime
from dav.benchmark import iter_episode_tasks, run_benchmark, run_episode_group
from dav.scenarios import ScenarioConfig


def options():
    return dict(scenarios={"derived": ScenarioConfig(recovery_mode="derived")},
                topologies=("diamond",), policies=("no_verification", "exact_h1", "exact_h2"),
                episodes=3, rollouts=8, seed=45, trace=True)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def without_time(rows):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_shared_episode_group_matches_legacy_api():
    opts = options()
    expected, expected_traces = run_benchmark(**opts)
    rows, traces = [], []
    for t in iter_episode_tasks(**opts):
        r, x = run_episode_group(t)
        rows.extend(r)
        traces.extend(x)
    assert without_time(rows) == without_time(expected)
    assert traces == expected_traces


def test_incremental_commit_before_next_group(tmp_path, monkeypatch, capsys):
    opts = options()
    out = tmp_path / "incremental.csv"
    original = runtime._execute
    def observe(task):
        ep = task[3]
        assert len(read_rows(out)) == ep * len(opts["policies"])
        with sqlite3.connect(out.with_suffix(".checkpoint.sqlite3")) as db:
            assert db.execute("SELECT count(*) FROM completed").fetchone()[0] == ep
        return original(task)
    monkeypatch.setattr(runtime, "_execute", observe)
    result = runtime.run_managed(output=out, **opts, progress_interval=.001)
    assert result == dict(completed=3, failed=0, total=3, record_count=9)
    assert len(read_rows(out)) == 9
    assert len(read_jsonl(out.with_suffix(".trace.jsonl"))) == 9
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["record_count"] == 9
    log = capsys.readouterr().out
    assert "100.0%" in log and "ETA" in log


def test_failure_isolation_and_resume_retries_only_failed_group(tmp_path, monkeypatch):
    opts = options()
    out = tmp_path / "failed.csv"
    original = runtime.run_episode_group
    def fail(task):
        if task[3] == 1:
            raise RuntimeError("injected failure")
        return original(task)
    monkeypatch.setattr(runtime, "run_episode_group", fail)
    first = runtime.run_managed(output=out, **opts)
    assert first["completed"] == 2
    assert first["failed"] == 1
    assert {r["episode"] for r in read_rows(out)} == {"0", "2"}
    assert len(read_rows(out)) == 6
    errors = read_jsonl(out.with_suffix(".errors.jsonl"))
    assert len(errors) == 1 and errors[0]["episode"] == 1
    assert "injected failure" in errors[0]["traceback"]
    calls = []
    def record(task):
        calls.append(task[3])
        return original(task)
    monkeypatch.setattr(runtime, "run_episode_group", record)
    second = runtime.run_managed(output=out, **opts, resume=True)
    assert calls == [1]
    assert second["record_count"] == 9 and second["failed"] == 0
    assert len(read_jsonl(out.with_suffix(".errors.jsonl"))) == 1
    assert [int(r["episode"]) for r in read_rows(out)] == [0]*3 + [1]*3 + [2]*3


def test_interruption_rebuilds_corrupt_exports_and_skips_committed(tmp_path, monkeypatch):
    opts = options()
    out = tmp_path / "interrupted.csv"
    original = runtime._execute
    def interrupt(task):
        if task[3] == 1:
            raise KeyboardInterrupt
        return original(task)
    monkeypatch.setattr(runtime, "_execute", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runtime.run_managed(output=out, **opts)
    assert len(read_rows(out)) == 3
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert manifest["status"] == "interrupted"
    out.write_text("truncated csv", encoding="utf-8")
    out.with_suffix(".trace.jsonl").write_text("truncated trace", encoding="utf-8")
    calls = []
    def record(task):
        calls.append(task[3])
        return original(task)
    monkeypatch.setattr(runtime, "_execute", record)
    resumed = runtime.run_managed(output=out, **opts, resume=True)
    assert calls == [1, 2]
    assert resumed["record_count"] == 9
    assert len(read_jsonl(out.with_suffix(".trace.jsonl"))) == 9
    reference = tmp_path / "reference.csv"
    runtime.run_managed(output=reference, **opts)
    assert without_time(read_rows(out)) == without_time(read_rows(reference))
    assert read_jsonl(out.with_suffix(".trace.jsonl")) == read_jsonl(reference.with_suffix(".trace.jsonl"))


def test_resume_refuses_changed_config_source_or_overwrite(tmp_path, monkeypatch):
    opts = options()
    out = tmp_path / "guard.csv"
    runtime.run_managed(output=out, **opts)
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        runtime.run_managed(output=out, **opts)
    with pytest.raises(ValueError, match="不匹配"):
        runtime.run_managed(output=out, **dict(opts, seed=46), resume=True)
    with pytest.raises(ValueError, match="不匹配"):
        runtime.run_managed(output=out, **dict(opts, trace=False), resume=True)
    monkeypatch.setattr(runtime, "_source_digest", lambda: "different source")
    with pytest.raises(ValueError, match="不匹配"):
        runtime.run_managed(output=out, **opts, resume=True)
    assert out.read_bytes() == before


def test_old_csv_cannot_be_used_as_checkpoint(tmp_path):
    out = tmp_path / "old.csv"
    out.write_text("old", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        runtime.run_managed(output=out, **options(), resume=True)
    assert out.read_text(encoding="utf-8") == "old"


def test_completed_resume_does_not_execute_again(tmp_path, monkeypatch):
    out = tmp_path / "complete.csv"
    opts = options()
    runtime.run_managed(output=out, **opts)
    original = out.read_bytes()
    def unexpected(task):
        pytest.fail("completed group was executed again")
    monkeypatch.setattr(runtime, "_execute", unexpected)
    result = runtime.run_managed(output=out, **opts, resume=True)
    assert result["record_count"] == 9
    assert out.read_bytes() == original


def test_spawn_parallel_matches_serial_including_trace(tmp_path):
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if available < 2:
        pytest.skip("需要至少两个可用 CPU")
    opts = dict(options(), episodes=2)
    a, b = tmp_path / "serial.csv", tmp_path / "parallel.csv"
    runtime.run_managed(output=a, **opts, workers=1)
    runtime.run_managed(output=b, **opts, workers=2)
    assert without_time(read_rows(a)) == without_time(read_rows(b))
    assert read_jsonl(a.with_suffix(".trace.jsonl")) == read_jsonl(b.with_suffix(".trace.jsonl"))


def test_lock_prevents_two_writers(tmp_path):
    out = tmp_path / "locked.csv"
    with runtime._lock(out.with_suffix(".lock")):
        with pytest.raises(ValueError, match="占用"):
            runtime.run_managed(output=out, **options())
    assert not out.exists()


@pytest.mark.parametrize("kwargs", [{"workers": 0}, {"progress_interval": 0},
                                    {"progress_interval": float("nan")}])
def test_invalid_runtime_parameters(tmp_path, kwargs):
    with pytest.raises(ValueError):
        runtime.run_managed(output=tmp_path / "invalid.csv", **options(), **kwargs)
