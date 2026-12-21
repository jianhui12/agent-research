from dataclasses import asdict
import json

import pytest

from dav.benchmark import run_benchmark
from dav.recovery_risk_diagnostic import POLICY, _tasks, main, replay_episode, summarize
from dav.scenarios import ScenarioConfig


def sample(tmp_path):
    s = ScenarioConfig(recovery_semantics="transactional", intrinsic_error=.7,
                       recovery_budget=8)
    opts = dict(topologies=["diamond"], policies=[POLICY], seed=54, episodes=3, trace=True)
    _, traces = run_benchmark(scenarios={"txn": s}, **opts)
    manifest = dict(**opts, scenarios={"txn": asdict(s)}, status="complete", source_sha256="test")
    path = tmp_path/"trace.jsonl"
    path.write_text("".join(json.dumps(t)+"\n" for t in traces))
    return manifest, path


def test_cli_and_replay(tmp_path):
    manifest, trace = sample(tmp_path)
    mp = tmp_path/"manifest.json"
    mp.write_text(json.dumps(manifest))
    args = ["--manifest", str(mp), "--trace", str(trace), "--output", str(tmp_path/"risk.jsonl")]
    main(args)
    report = json.loads((tmp_path/"risk.summary.json").read_text())
    rows = [json.loads(line) for line in (tmp_path/"risk.jsonl").read_text().splitlines()]
    assert rows and report["all"] == summarize(rows)
    assert report["all"]["max_q_error"] < 1e-9
    with pytest.raises(SystemExit):
        main(args)


def test_trace_validation(tmp_path):
    manifest, trace = sample(tmp_path)
    tasks = list(_tasks(manifest, trace, .5))
    task = next(z for z in tasks if any(st["recovery"] for st in z[0]["steps"]))
    next(st for st in task[0]["steps"] if st["recovery"])["decision"]["expected_total"] += 1
    with pytest.raises(ValueError, match="Q mismatch"):
        replay_episode(task)
    trace.write_text(trace.read_text().splitlines()[0])
    with pytest.raises(ValueError, match="Missing"):
        list(_tasks(manifest, trace, .5))


def test_auc_ties_and_no_commits():
    rows = [dict(harmed=y, p_harm=p, committed=False, realized_delta=0,
                 q_error=0, alternatives=[], expected_degradation=0)
            for y, p in [(True, .5), (False, .5), (False, .2)]]
    stats = summarize(rows)
    assert stats["attempts"]["auc"] == .75
    assert stats["commits"] == {"n": 0}
