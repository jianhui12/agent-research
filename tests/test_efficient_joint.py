"""v0.7 回归：精确等值、完美信息下界、条件计划、资源上限及实验接口。"""
import json
import math

import pytest

from dav.benchmark import run_benchmark, summarize_benchmark
from dav.efficient_joint_planner import EfficientJointPlanner
from dav.exact_belief import ExactLimitExceeded
from dav.experiment_policies import BENCHMARK_POLICIES, JOINT_POLICIES, make_benchmark_policy
from dav.joint_actions import recovery_candidates
from dav.joint_demo import make_counterexample
from dav.joint_information_bound import PerfectInformationBound, BoundLimitExceeded
from dav.joint_planner import JointPlanner
from dav.scenarios import ScenarioConfig, make_scenario


def _rank(decision):
    return {(e.action.kind, e.action.version_id): e.expected_total for e in decision.ranking}


def _assert_equivalent(reference, efficient):
    assert efficient.baseline_cost == pytest.approx(reference.baseline_cost, abs=1e-10)
    assert efficient.expected_total == pytest.approx(reference.expected_total, abs=1e-10)
    assert _rank(efficient) == pytest.approx(_rank(reference), abs=1e-10)
    if reference.action_kind == "stop":
        assert efficient.action_kind == "stop"
    elif (efficient.action_kind, efficient.version_id) != (reference.action_kind, reference.version_id):
        # 旧版精确浮点排序没有 near-tie 合并。不同最优动作只有在数值
        # 等值时才允许；实际 benchmark 仍需报告这类轨迹差异。
        key = (efficient.action_kind, efficient.version_id)
        assert _rank(reference)[key] == pytest.approx(reference.expected_total, abs=1e-10)


def _bound(state, config, **kwargs):
    planner = JointPlanner(config)
    planner.states = planner.replays = 0
    templates = {v: planner._branches(state, v) for v in recovery_candidates(state)}
    return PerfectInformationBound(state, config, templates, **kwargs)


def test_perfect_information_analytic_counterexample():
    s, cfg = make_counterexample()
    bound = _bound(s, cfg)
    assert bound.value({}) == pytest.approx(3.12)
    assert bound.value({"B@v1": "pass"}) == pytest.approx(0)
    assert bound.value({"B@v1": "fail"}) == pytest.approx(26/3)
    assert bound.value({"A@v1": "fail"}) == pytest.approx(10)
    for evidence in ({}, {"B@v1": "fail"}, {"A@v1": "pass"}):
        child = s.fork()
        for v, label in evidence.items():
            child.record_verification(v, label)
        reference = JointPlanner(cfg, verification_depth=1, recovery_depth=1).decide(child)
        assert bound.value(evidence) <= reference.expected_total+1e-10


def test_perfect_information_preserves_stochastic_future_recovery():
    s, cfg = make_counterexample()
    s.graph.versions["A@v1"].repair_success_prob = .9
    s.graph.versions["B@v1"].recompute_success_prob = .95
    bound = _bound(s, cfg)
    # A 错时：源失败 33；源成功后下游成功 10、失败 36。
    qa = .1*33 + .9*(.95*10+.05*36)
    # A 正确但 B 错时，只重算 B 更优。
    qb = .95*7+.05*33
    assert qa == pytest.approx(13.47)
    assert qb == pytest.approx(8.3)
    assert bound.value({}) == pytest.approx(.2*qa+.16*qb)
    assert bound.value({"B@v1":"fail"}) == pytest.approx((.2*qa+.16*qb)/.36)


@pytest.mark.parametrize("memoize,bound_pruning", [(True, False), (False, True), (True, True)])
def test_counterexample_full_root_ranking_and_contingencies(memoize, bound_pruning):
    s, cfg = make_counterexample()
    ref = JointPlanner(cfg, verification_depth=2, recovery_depth=1).decide(s)
    d = EfficientJointPlanner(cfg, verification_depth=2, recovery_depth=1,
                              memoize=memoize, bound_pruning=bound_pruning).decide(s)
    _assert_equivalent(ref, d)
    assert (d.action_kind, d.version_id) == ("verify", "B@v1")
    assert d.expected_total == pytest.approx(3.98)
    branches = {x.observation: x for x in d.continuations}
    assert branches["pass"].probability == pytest.approx(.64)
    assert branches["pass"].next_action_kind == "stop"
    assert branches["fail"].probability == pytest.approx(.36)
    assert branches["fail"].next_action_kind == "verify"
    assert branches["fail"].next_version_id == "A@v1"
    assert branches["fail"].continuation_cost == pytest.approx(29/3)
    assert all(b.verification_remaining == 2 and b.recovery_remaining == 2
               for b in d.continuations)
    assert math.fsum(b.probability*(b.immediate_cost+b.continuation_cost)
                     for b in d.continuations) == pytest.approx(d.expected_total)
    if bound_pruning:
        assert d.bound_evaluations > 0 and d.pruned_verifications > 0
    else:
        assert d.memo_hits > 0
    assert s.observations == {} and s.recovery_results == {}


def test_evidence_merge_respects_budget_and_depth():
    s, cfg = make_counterexample()
    a, b = s.fork(), s.fork()
    a.record_verification("A@v1", "pass")
    a.record_verification("B@v1", "fail")
    b.record_verification("B@v1", "fail")
    b.record_verification("A@v1", "pass")
    key = EfficientJointPlanner._key
    assert key(a, 0, 1) == key(b, 0, 1)
    assert key(a, 0, 1) != key(b, 1, 1)
    assert key(a, 0, 1) != key(b, 0, 2)
    c = b.fork()
    c.budgets.verification_remaining = .0001
    assert key(a, 0, 1) != key(c, 0, 1)


def test_memo_reduces_evaluated_states():
    s, cfg = make_counterexample()
    ref = JointPlanner(cfg, verification_depth=2, recovery_depth=1).decide(s)
    d = EfficientJointPlanner(cfg, verification_depth=2, recovery_depth=1,
                              bound_pruning=False).decide(s)
    _assert_equivalent(ref, d)
    assert d.memo_hits > 0
    assert d.search_states < ref.search_states
    assert d.recovery_replays == ref.recovery_replays


@pytest.mark.parametrize("limit", [{"max_pi_old_variables": 1}, {"max_pi_cells": 1},
                                    {"max_pi_joint_variables": 2}])
def test_bound_limit_disables_only_pruning(limit):
    s, cfg = make_counterexample()
    ref = JointPlanner(cfg, verification_depth=2, recovery_depth=1).decide(s)
    d = EfficientJointPlanner(cfg, verification_depth=2, recovery_depth=1,
                              **limit).decide(s)
    _assert_equivalent(ref, d)
    assert d.bound_skips > 0
    assert d.pruned_verifications == 0


def test_bound_limit_is_explicit_in_standalone_api():
    s, cfg = make_counterexample()
    with pytest.raises(BoundLimitExceeded):
        _bound(s, cfg, max_old_variables=1)


@pytest.mark.parametrize("profile", ["legacy", "derived"])
def test_noisy_diamond_exact_equivalence(profile):
    s, cfg = make_scenario("diamond", ScenarioConfig(
        recovery_mode="acquire" if profile=="legacy" else "derived",
        verification_budget=3, recovery_budget=4))
    ref = JointPlanner(cfg, verification_depth=2, recovery_depth=1).decide(s)
    d = EfficientJointPlanner(cfg, verification_depth=2, recovery_depth=1).decide(s)
    _assert_equivalent(ref, d)
    assert d.search_states <= ref.search_states
    assert d.recovery_replays <= ref.recovery_replays


def test_multi_recovery_scopes_do_not_merge_across_graphs():
    s, cfg = make_counterexample()
    ref = JointPlanner(cfg, verification_depth=2, recovery_depth=2).decide(s)
    d = EfficientJointPlanner(cfg, verification_depth=2, recovery_depth=2).decide(s)
    _assert_equivalent(ref, d)
    assert d.expected_total == pytest.approx(3.98)


def test_recover_continuations_include_actual_branch_budgets():
    s, cfg = make_counterexample(upstream_only=True)
    s.record_verification("B@v1", "fail")
    d = EfficientJointPlanner(cfg, verification_depth=1, recovery_depth=1).decide(s)
    assert (d.action_kind, d.version_id) == ("recover", "A@v1")
    assert len(d.continuations) == 1
    b = d.continuations[0]
    assert b.observation == "recover"
    assert b.next_action_kind == "stop"
    assert b.verification_remaining == 0 and b.recovery_remaining == 0
    assert b.immediate_cost == pytest.approx(6)
    assert b.continuation_cost == pytest.approx(0)
    assert b.recovery_events == (("repair", "A@v1", "succeeded", "A@v2"),
                                 ("recompute", "B@v1", "succeeded", "B@v2"))


def test_actual_search_limit_not_silently_disabled():
    s, cfg = make_counterexample()
    with pytest.raises(ExactLimitExceeded):
        EfficientJointPlanner(cfg, max_search_states=1).decide(s)


def test_restricted_candidate_pi_not_allowed():
    s, cfg = make_counterexample()
    with pytest.raises(ValueError):
        EfficientJointPlanner(cfg, failed_only=True)
    ref = JointPlanner(cfg, failed_only=True).decide(s)
    d = EfficientJointPlanner(cfg, failed_only=True, bound_pruning=False).decide(s)
    _assert_equivalent(ref, d)


def test_benchmark_ablation_and_new_trace_fields():
    names = ("joint_v2r1", "joint_v2r1_memo", "joint_v2r1_bound", "joint_v2r1_efficient")
    cfg = ScenarioConfig(recovery_mode="derived", verification_budget=2, recovery_budget=4)
    rows, traces = run_benchmark(scenarios={"derived": cfg}, topologies=("diamond",),
                                 policies=names, episodes=1, seed=46, trace=True)
    assert len(rows) == len(traces) == 4
    assert set(names).issubset(JOINT_POLICIES)
    assert set(names).isdisjoint(BENCHMARK_POLICIES)
    assert all(r["rollouts"] == 0 for r in rows)
    assert all(t["initial_truth"] == traces[0]["initial_truth"] for t in traces)
    for t in traces[1:]:
        decisions = [s["decision"] for s in t["steps"]]
        if t["stop_decision"]:
            decisions.append(t["stop_decision"])
        assert decisions and all("continuations" in d for d in decisions)
        for d in decisions:
            if d["action_kind"] != "stop":
                assert math.fsum(b["probability"] for b in d["continuations"]) == pytest.approx(1)
                assert math.fsum(b["probability"]*(b["immediate_cost"]+b["continuation_cost"])
                                 for b in d["continuations"]) == pytest.approx(d["expected_total"])
    for r in rows:
        assert r["joint_memo_hits"] >= 0 and r["joint_pruned_verifications"] >= 0
        assert r["verification_cost"] <= 2 and r["recovery_cost"] <= 4
    assert len(summarize_benchmark(rows)) == 4
    json.dumps(traces, allow_nan=False)
