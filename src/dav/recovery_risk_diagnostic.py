"""Offline replay of transactional joint_v1r1 decisions. No policy changes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import groupby
import json
import math
from pathlib import Path
import random
from statistics import fmean

from .benchmark import iter_episode_tasks
from .benchmark_runtime import _source_digest
from .joint_actions import JointAction, execute_joint_action
from .joint_sampler import sample_prior_world
from .latent_state import ScenarioNoise
from .objective import evaluate_realized
from .recovery_risk import estimate_recovery_risk
from .scenarios import ScenarioConfig, make_scenario

POLICY = "joint_v1r1"


def _forecast(state, config, version, logged_q):
    risk = estimate_recovery_risk(state, version, config)
    dist = risk.distribution
    if not math.isclose(risk.expected_total, logged_q, abs_tol=1e-9, rel_tol=1e-10):
        raise ValueError(f"Q mismatch at {version}: {risk.expected_total} vs {logged_q}")
    return dict(version=version, p_commit=risk.p_commit,
                loss_pairs=[asdict(pair) for pair in dist.pairs],
                p_harm=dist.p_harm, p_harm_given_commit=risk.p_harm_given_commit,
                p_improve=dist.p_improve, expected_degradation=dist.expected_degradation,
                expected_improvement=dist.expected_improvement, expected_old=dist.expected_old,
                expected_new=dist.expected_new, expected_recovery_cost=risk.expected_recovery_cost,
                expected_total=risk.expected_total, q_error=abs(risk.expected_total-logged_q))


def _predict(state, config, step, gap):
    decision = step["decision"]
    version = step["version_id"]
    if decision["recovery_depth"] != 1 or decision["verification_depth"] != 1:
        raise ValueError("Expected V1R1 trace")
    chosen = _forecast(state, config, version, decision["expected_total"])
    if not math.isclose(chosen["expected_old"], decision["baseline_cost"], abs_tol=1e-9):
        raise ValueError("Original target risk disagrees with STOP")
    alternatives = []
    for item in decision["ranking"]:
        action, q = item["action"], item["expected_total"]
        # Ignore actions already dominated by STOP on both mean and degradation.
        if (action["kind"] == "recover" and action["version_id"] != version
                and q <= decision["expected_total"] + gap + 1e-12
                and q < decision["baseline_cost"]):
            alternatives.append(_forecast(state, config, action["version_id"], q))
    return dict(**chosen, alternatives=alternatives)


def _loss(state, config, truth):
    out = evaluate_realized(state, config, truth)
    return out.error_loss + out.blocked_loss


def replay_episode(task):
    trace, scenario, seed, gap = task
    state, config = make_scenario(trace["topology"], scenario, graph_seed=trace["graph_seed"])
    rng = random.Random(trace["environment_seed"])
    truth_seed, _, noise_seed = (rng.getrandbits(64) for _ in range(3))
    truth = sample_prior_world(state.graph, seed=truth_seed)
    noise = ScenarioNoise(noise_seed)
    if sorted(map(tuple, trace["initial_edges"])) != sorted(state.graph.graph.edges()):
        raise ValueError("Initial graph mismatch")
    if truth != trace["initial_truth"]:
        raise ValueError("Initial world mismatch")
    rows = []
    for i, step in enumerate(trace["steps"]):
        if i != step["index"] or asdict(state.checkpoint()) != step["budget_before"]:
            raise ValueError("Step index or budget mismatch")
        action = JointAction(step["action_kind"], step["version_id"])
        if action.kind == "recover":
            row = _predict(state, config, step, gap)
            old = _loss(state, config, truth)
        transition = execute_joint_action(state, action, truth, noise)
        truth = transition.truth
        if (transition.observation != step["observation"]
                or asdict(state.checkpoint()) != step["budget_after"]):
            raise ValueError("Observation or budget mismatch")
        if action.kind == "recover":
            outcome = transition.recovery
            logged = step["recovery"]
            if (outcome.transaction_status != logged["transaction_status"]
                    or outcome.replacements != logged["replacements"]
                    or outcome.recovery_spent != logged["spent"]):
                raise ValueError("Transaction replay mismatch")
            delta = _loss(state, config, truth) - old
            rows.append(dict(seed=seed, scenario=trace["scenario_id"], topology=trace["topology"],
                             episode=trace["episode"], step=i, **row,
                             committed=outcome.transaction_status == "committed",
                             realized_delta=delta, harmed=delta > 0))
    if truth != trace["final_truth"]:
        raise ValueError("Final world mismatch")
    return rows


def _tasks(manifest, trace_path, gap):
    scenarios = {sid: ScenarioConfig(**v) for sid, v in manifest["scenarios"].items()
                 if v["recovery_semantics"] == "transactional"}
    if (manifest["status"] != "complete" or not scenarios
            or POLICY not in manifest["policies"] or not manifest["trace"]):
        raise ValueError("Need a complete transactional joint_v1r1 trace")
    expected = {(sid, t, i): (env, planner, graph)
                for sid, _, t, i, env, planner, graph, *_ in iter_episode_tasks(
                    scenarios=scenarios, topologies=manifest["topologies"], policies=[POLICY],
                    episodes=manifest["episodes"], seed=manifest["seed"])}
    with trace_path.open(encoding="utf-8") as handle:
        for line in handle:
            x = json.loads(line)
            if x["policy"] != POLICY or x["scenario_id"] not in scenarios:
                continue
            key = x["scenario_id"], x["topology"], x["episode"]
            seeds = x["environment_seed"], x["planner_seed"], x["graph_seed"]
            if x["recovery_semantics"] != "transactional" or expected.pop(key, None) != seeds:
                raise ValueError(f"Unexpected, duplicate or mismatched episode {key}")
            yield x, scenarios[key[0]], manifest["seed"], gap
    if expected:
        raise ValueError(f"Missing {len(expected)} episodes")


def _scores(rows, field):
    if not rows:
        return {"n": 0}
    # Treat numerical roundoff between equivalent posteriors as ties.
    def score(row):
        return round(row[field], 12)

    ordered = sorted(rows, key=score)
    concordant = positives = negatives = 0
    for _, group in groupby(ordered, key=score):
        labels = [r["harmed"] for r in group]
        pos = sum(labels)
        neg = len(labels) - pos
        concordant += pos * (negatives + .5 * neg)
        positives += pos
        negatives += neg
    return dict(n=len(rows), harmful=positives, observed=positives/len(rows),
                predicted=fmean(r[field] for r in rows),
                brier=fmean((r[field]-r["harmed"])**2 for r in rows),
                auc=concordant/(positives*negatives) if positives and negatives else None)


def summarize(rows):
    result = dict(attempts=_scores(rows, "p_harm"),
                  commits=_scores([r for r in rows if r["committed"]], "p_harm_given_commit"))
    if rows:
        result.update(mean_predicted_degradation=fmean(r["expected_degradation"] for r in rows),
                      mean_observed_degradation=fmean(max(0., r["realized_delta"]) for r in rows),
                      max_q_error=max(x["q_error"] for r in rows for x in [r, *r["alternatives"]]),
                      with_alternative=sum(bool(r["alternatives"]) for r in rows),
                      with_lower_degradation=sum(any(
                          a["expected_degradation"] < r["expected_degradation"]-1e-10
                          for a in r["alternatives"]) for r in rows))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file")
    parser.add_argument("--gap", type=float, default=.5, help="Maximum extra expected J")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if not math.isfinite(args.gap) or args.gap < 0 or args.workers < 1:
        parser.error("Require finite gap >= 0 and workers >= 1")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = _tasks(manifest, args.trace, args.gap)
    summary = args.output.with_suffix(".summary.json")
    if args.output.exists() or summary.exists() or args.output == summary:
        parser.error("Choose a fresh output path")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, batch in enumerate(pool.map(replay_episode, tasks, chunksize=4), start=1):
            rows.extend(batch)
            if n % 100 == 0:
                print(f"{n} episodes, {len(rows)} recovery attempts", flush=True)
    report = dict(seed=manifest["seed"], policy=POLICY, gap=args.gap,
                  source_sha256=manifest["source_sha256"], diagnostic_sha256=_source_digest(),
                  all=summarize(rows), groups={})
    for sid, spec in manifest["scenarios"].items():
        if spec["recovery_semantics"] == "transactional":
            report["groups"][sid] = {
                t: summarize([r for r in rows if r["scenario"] == sid and r["topology"] == t])
                for t in manifest["topologies"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=handle)
    with summary.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, allow_nan=False, indent=2)
    print(json.dumps(report["all"], allow_nan=False))


if __name__ == "__main__":
    main()
