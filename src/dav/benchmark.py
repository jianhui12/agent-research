"""DAV 配对实验入口：支持增量保存、断点续跑和多进程。

运行 python -m dav.benchmark --help 查看参数；dav.pilot 保持不变。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import itertools
import math
import json
from pathlib import Path
import random
from statistics import fmean
from time import perf_counter

from .experiment_policies import (AVAILABLE_POLICIES, BENCHMARK_POLICIES,
                                  EXACT_POLICIES, JOINT_POLICIES, RISK_POLICIES,
                                  make_benchmark_policy)
from .scenarios import PROFILES, SCENARIO_TOPOLOGIES, ScenarioConfig, make_scenario
from .simulator import SyntheticSimulator
from .recovery_engine import RECOVERY_SEMANTICS


def _commit_delta(outcome, result, config):
    """Offline target loss change at this commit, before subsequent actions.

    Transactional benchmark worlds start fully available and stay so. Version
    truth is immutable; the final truth map retains every historic version.
    """
    if outcome.transaction_status != "committed":
        return None
    weights = {t.logical_node_id: t.error_loss for t in config.targets}
    truth = result.final_truth
    versions = result.final_state.graph.versions
    return math.fsum(weights.get(versions[old].node_id, 0.) * (truth[new] - truth[old])
                     for old, new in outcome.replacements.items())


def _trace(result, row, config):
    """Offline only: truth is never passed to make_policy or decide."""
    steps = []
    for s in result.steps:
        recovery = s.recovery
        steps.append({
            "index": s.index,
            "version_id": s.decision.version_id,
            "observation": s.observation,
            "action_kind": getattr(s.decision, "action_kind", "verify"),
            "true_error": result.final_truth[s.decision.version_id],
            "budget_before": asdict(s.budget_before),
            "budget_after": asdict(s.budget_after),
            "decision": asdict(s.decision),
            "recovery": None if recovery is None else {
                "source": recovery.source_version_id,
                "replacements": recovery.replacements,
                "affected": sorted(recovery.affected),
                "blocked": sorted(recovery.blocked),
                "events": [asdict(e) for e in recovery.events],
                "spent": recovery.recovery_spent,
                "commit_loss_delta": _commit_delta(recovery, result, config),
                "transaction_status": recovery.transaction_status,
                "discarded_replacements": recovery.discarded_replacements,
                "discarded_blocked": sorted(recovery.discarded_blocked),
            },
        })
    return {
        **{k: row[k] for k in ("scenario_id", "topology", "episode", "policy",
                                "environment_seed", "planner_seed", "graph_seed", "recovery_semantics")},
        "initial_truth": result.initial_truth,
        "final_truth": result.final_truth,
        "steps": steps,
        "stop_reason": result.stop_reason,
        "stop_decision": None if result.stop_decision is None else asdict(result.stop_decision),
        "targets": [asdict(t) for t in result.targets],
        "objective": asdict(result.objective),
    }


def _episode_row(result, state, config):
    targets = {t.logical_node_id for t in config.targets}
    initial_success = all(
        state.is_usable(state.current_version_id(t))
        and not result.initial_truth[state.current_version_id(t)]
        for t in targets
    )
    # 恢复不是验证器观测；既有 steps / TP / FP / TN / FN 定义保持不变。
    checks = [(s, result.final_truth[s.decision.version_id]) for s in result.steps
              if s.observation in ("pass", "fail")]
    observed = state.observations
    independent = no_direct_fail = deferred = 0
    for step in result.steps:
        v = step.decision.version_id
        if step.observation == "recover":
            independent += 1
            no_direct_fail += observed.get(v) != "fail"
        else:
            observed[v] = step.observation
            deferred += step.observation == "fail" and step.recovery is None
    decisions = [s.decision for s in result.steps]
    if result.stop_decision is not None:
        decisions.append(result.stop_decision)
    recoveries = [s.recovery for s in result.steps if s.recovery is not None]
    rollbacks = [o for o in recoveries if o.transaction_status == "rolled_back"]
    events = [e for o in recoveries for e in o.events]
    deltas = [_commit_delta(o, result, config) for o in recoveries
              if o.transaction_status == "committed"]
    o = result.objective
    return {
        "total_cost": o.total, "error_loss": o.error_loss, "blocked_loss": o.blocked_loss,
        "verification_cost": o.verification_cost, "recovery_cost": o.recovery_cost,
        "success": int(result.success), "initial_success": int(initial_success),
        "corrected": int(not initial_success and result.success),
        "degraded": int(initial_success and not result.success),
        "completion_rate": result.completion_rate,
        "correct_output_rate": result.correct_output_rate,
        "steps": len(checks),
        "action_steps": len(result.steps),
        "independent_recoveries": independent,
        "recoveries_without_direct_fail": no_direct_fail,
        "deferred_failures": deferred,
        "joint_search_states": sum(getattr(d, "search_states", 0) for d in decisions),
        "joint_recovery_replays": sum(getattr(d, "recovery_replays", 0) for d in decisions),
        "joint_memo_hits": sum(getattr(d, "memo_hits", 0) for d in decisions),
        "joint_memo_entries": sum(getattr(d, "memo_entries", 0) for d in decisions),
        "joint_bound_evaluations": sum(getattr(d, "bound_evaluations", 0) for d in decisions),
        "joint_bound_skips": sum(getattr(d, "bound_skips", 0) for d in decisions),
        "joint_pi_cells": sum(getattr(d, "pi_cells", 0) for d in decisions),
        "joint_pruned_verifications": sum(getattr(d, "pruned_verifications", 0) for d in decisions),
        "first_selected": checks[0][0].decision.version_id if checks else "",
        "target_checks": sum(result.final_state.graph.versions[s.decision.version_id].node_id
                             in targets for s, _ in checks),
        "true_positive": sum(e and s.observation == "fail" for s, e in checks),
        "false_positive": sum(not e and s.observation == "fail" for s, e in checks),
        "true_negative": sum(not e and s.observation == "pass" for s, e in checks),
        "false_negative": sum(e and s.observation == "pass" for s, e in checks),
        "transaction_commits": len(deltas),
        "harmful_commits": sum(d > 0 for d in deltas),
        "beneficial_commits": sum(d < 0 for d in deltas),
        "realized_degradation": math.fsum(max(d, 0.) for d in deltas),
        "realized_improvement": math.fsum(max(-d, 0.) for d in deltas),
        "risk_stops": sum(d.reason == "risk_stop" for d in decisions),
        "transaction_rollbacks": len(rollbacks),
        "discarded_candidate_versions": sum(len(o.discarded_replacements) for o in rollbacks),
        "rollback_recovery_cost": sum(o.recovery_spent for o in rollbacks),
        "recovery_failed_events": sum(e.outcome == "failed" for e in events),
        "recovery_budget_exhausted_events": sum(e.outcome == "budget_exhausted" for e in events),
        "recovery_blocked_input_events": sum(e.outcome == "blocked_input" for e in events),
        "repair_attempts": sum(e.action == "repair" and e.outcome in ("succeeded", "failed")
                               for e in events),
        "recompute_attempts": sum(e.action == "recompute" and e.outcome in ("succeeded", "failed")
                                  for e in events),
        "stop_reason": result.stop_reason,
    }


def iter_episode_tasks(*, scenarios, topologies=("chain", "diamond", "fanout"),
                       policies=BENCHMARK_POLICIES, episodes=10, rollouts=64,
                       posterior_samples=5000, seed=0, trace=False):
    """保持原始种子生成顺序；一个任务包含同一环境下的全部配对策略。"""
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be positive")
    if type(rollouts) is not int or rollouts < 2:
        raise ValueError("rollouts must be at least 2")
    if type(posterior_samples) is not int or posterior_samples < 20:
        raise ValueError("posterior_samples must be at least 20")
    if (not scenarios or not topologies or not policies
            or len(set(topologies)) != len(topologies)
            or len(set(policies)) != len(policies)
            or any(t not in SCENARIO_TOPOLOGIES for t in topologies)
            or any(p not in AVAILABLE_POLICIES for p in policies)
            or any(not isinstance(c, ScenarioConfig) for c in scenarios.values())):
        raise ValueError("Invalid benchmark scenarios, topologies or policies")
    if set(policies).intersection(RISK_POLICIES) and any(
            c.recovery_semantics != "transactional" for c in scenarios.values()):
        raise ValueError("Risk policies require --recovery-semantics transactional")
    rng = random.Random(seed)
    graph_rng = random.Random(seed ^ 0x444156)
    seeds = [(rng.getrandbits(64), rng.getrandbits(64), graph_rng.getrandbits(64))
             for _ in range(episodes)]
    for scenario_id, scenario in scenarios.items():
        for topology in topologies:
            for episode, (environment_seed, planner_seed, graph_seed) in enumerate(seeds):
                yield (scenario_id, scenario, topology, episode, environment_seed,
                       planner_seed, graph_seed, tuple(policies), rollouts,
                       posterior_samples, trace)


def run_episode_group(task):
    """复用原始模拟、指标和轨迹逻辑；完整配对组作为保存单位。"""
    (scenario_id, scenario, topology, episode, environment_seed,
     planner_seed, graph_seed, policies, rollouts, posterior_samples, trace) = task
    parameters = asdict(scenario)
    parameters["target_error_loss"] = parameters.pop("error_loss")
    parameters["target_blocked_loss"] = parameters.pop("blocked_loss")
    rows, traces = [], []
    state, config = make_scenario(topology, scenario, graph_seed=graph_seed)
    sim = SyntheticSimulator(config, initial_posterior_samples=posterior_samples)
    expected_world = None
    for name in policies:
        policy = make_benchmark_policy(
            name, config, seed=planner_seed, rollouts=rollouts,
            posterior_samples=posterior_samples)
        start = perf_counter()
        try:
            result = sim.run(state, policy, seed=environment_seed)
        except Exception as exc:
            raise RuntimeError(
                f"Benchmark failed: scenario={scenario_id} topology={topology} "
                f"episode={episode} policy={name} environment_seed={environment_seed} "
                f"planner_seed={planner_seed} graph_seed={graph_seed}") from exc
        elapsed = perf_counter() - start
        if expected_world is None:
            expected_world = result.initial_truth
        elif expected_world != result.initial_truth:
            raise AssertionError("Initial truth differs across paired policies")
        row = {
            "scenario_id": scenario_id, "topology": topology,
            "episode": episode, "policy": name,
            "environment_seed": environment_seed, "planner_seed": planner_seed,
            "graph_seed": graph_seed, "rollouts": 0 if name in (*EXACT_POLICIES, *JOINT_POLICIES) else rollouts,
            "posterior_samples": posterior_samples,
            "nodes": len(state.graph.versions),
            "edges": state.graph.graph.number_of_edges(),
            "targets": len(config.targets),
            **parameters, **_episode_row(result, state, config),
            "seconds": elapsed,
        }
        rows.append(row)
        if trace:
            item = _trace(result, row, config)
            item["initial_edges"] = sorted(state.graph.graph.edges())
            traces.append(item)
    return rows, traces


def run_benchmark(*, scenarios, topologies=("chain", "diamond", "fanout"),
                  policies=BENCHMARK_POLICIES, episodes=10, rollouts=64,
                  posterior_samples=5000, seed=0, trace=False):
    """保留原始内存式 API、串行执行、返回顺序与异常语义。"""
    rows, traces = [], []
    for task in iter_episode_tasks(
            scenarios=scenarios, topologies=topologies, policies=policies,
            episodes=episodes, rollouts=rollouts, posterior_samples=posterior_samples,
            seed=seed, trace=trace):
        batch, batch_traces = run_episode_group(task)
        rows.extend(batch)
        traces.extend(batch_traces)
    return rows, traces


def summarize_benchmark(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["scenario_id"], row["topology"], row["policy"]), []).append(row)
    summary = []
    for (scenario, topology, policy), group in groups.items():
        n_wrong = sum(not r["initial_success"] for r in group)
        n_correct = len(group) - n_wrong
        checks = sum(r["steps"] for r in group)
        commits = sum(r.get("transaction_commits", 0) for r in group)
        harmful = sum(r.get("harmful_commits", 0) for r in group)
        costs = sorted((r["total_cost"] for r in group), reverse=True)
        summary.append({
            "scenario_id": scenario, "topology": topology, "policy": policy,
            "recovery_semantics": group[0].get("recovery_semantics", "destructive"),
            "episodes": len(group), "initial_wrong_count": n_wrong,
            "initial_correct_count": n_correct,
            **{key: fmean(r[key] for r in group) for key in (
                "total_cost", "error_loss", "blocked_loss", "success", "completion_rate",
                "correct_output_rate", "verification_cost", "recovery_cost", "seconds", "steps",
                "action_steps", "independent_recoveries", "recoveries_without_direct_fail",
                "deferred_failures", "joint_search_states", "joint_recovery_replays",
                "joint_memo_hits", "joint_memo_entries", "joint_bound_evaluations",
                "joint_bound_skips", "joint_pi_cells", "joint_pruned_verifications")},
            **{key: fmean(r.get(key, 0) for r in group) for key in (
                "transaction_commits", "transaction_rollbacks",
                "discarded_candidate_versions", "rollback_recovery_cost")},
            **{key: fmean(r.get(key, 0) for r in group) for key in (
                "harmful_commits", "beneficial_commits", "realized_degradation",
                "realized_improvement", "risk_stops")},
            "harmful_commit_rate": harmful / commits if commits else None,
            "worst_5pct_mean_cost": fmean(costs[:math.ceil(len(costs)/20)]),
            "correction_rate": sum(r["corrected"] for r in group) / n_wrong if n_wrong else None,
            "degradation_rate": sum(r["degraded"] for r in group) / n_correct if n_correct else None,
            "target_check_fraction": sum(r["target_checks"] for r in group) / checks if checks else None,
            "active_stop_rate": fmean(r["stop_reason"] in ("no_positive_gain", "risk_stop") for r in group),
            **{key: sum(r[key] for r in group) for key in (
                "true_positive", "false_positive", "true_negative", "false_negative",
                "recovery_failed_events", "recovery_budget_exhausted_events",
                "recovery_blocked_input_events")},
        })
    return summary


def _overrides(items):
    parsed = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or key not in ScenarioConfig.__dataclass_fields__ or key in parsed:
            raise ValueError(f"Invalid or duplicate scenario override: {item}")
        try:
            parsed[key] = json.loads(raw)
        except json.JSONDecodeError:
            parsed[key] = raw
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILES), default=["legacy"])
    parser.add_argument("--topologies", nargs="+", choices=SCENARIO_TOPOLOGIES,
                        default=["chain", "diamond", "fanout"])
    parser.add_argument("--policies", nargs="+", choices=AVAILABLE_POLICIES,
                        default=list(BENCHMARK_POLICIES))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--rollouts", type=int, default=64)
    parser.add_argument("--posterior-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verification-budgets", nargs="+", type=float)
    parser.add_argument("--recovery-budgets", nargs="+", type=float)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--recovery-semantics", nargs="+", choices=RECOVERY_SEMANTICS,
                        help="恢复机制实验轴；默认 destructive，可同时指定两种机制")
    parser.add_argument("--trace", action="store_true", help="Write offline JSONL episode traces")
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.csv"))
    parser.add_argument("--workers", type=int, default=1, help="并行进程数（默认 1）")
    parser.add_argument("--resume", action="store_true", help="从检查点继续，重试未完成或失败的配对组")
    parser.add_argument("--progress-interval", type=float, default=10,
                        help="进度刷新间隔（秒）")
    args = parser.parse_args()
    try:
        overrides = _overrides(args.set)
        if args.recovery_semantics is not None and "recovery_semantics" in overrides:
            raise ValueError("Use --recovery-semantics OR --set recovery_semantics, not both")
        scenarios = {}
        for name in args.profiles:
            base = replace(PROFILES[name], **overrides)
            for v, r, semantics in itertools.product(
                args.verification_budgets or [base.verification_budget],
                args.recovery_budgets or [base.recovery_budget],
                args.recovery_semantics or [base.recovery_semantics]):
                key = f"{name}_v{v:g}_r{r:g}"
                if semantics != "destructive":
                    key += "_txn"
                if key in scenarios:
                    raise ValueError(f"Duplicate scenario: {key}")
                scenarios[key] = replace(base, verification_budget=v, recovery_budget=r,
                                         recovery_semantics=semantics)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    from .benchmark_runtime import run_managed
    try:
        result = run_managed(
            output=args.output, scenarios=scenarios, topologies=tuple(args.topologies),
            policies=tuple(args.policies), episodes=args.episodes, rollouts=args.rollouts,
            posterior_samples=args.posterior_samples, seed=args.seed, trace=args.trace,
            workers=args.workers, resume=args.resume, progress_interval=args.progress_interval)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print("实验中断；已提交的配对组保留在检查点中，可使用 --resume 继续。", flush=True)
        raise SystemExit(130)
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
