"""验证联合规划的理论反例、动作语义、精确分支复用及实验接口。"""
import json
import math

import pytest

from dav.benchmark import run_benchmark, summarize_benchmark
from dav.exact_belief import ExactBelief, ExactLimitExceeded
from dav.exact_cost_estimator import ExactCostEstimator
from dav.experiment_policies import BENCHMARK_POLICIES, JOINT_POLICIES, AVAILABLE_POLICIES
from dav.joint_actions import (JointAction, execute_joint_action, recovery_candidates,
                               verify_successors, recover_successors)
from dav.joint_demo import make_counterexample
from dav.joint_planner import JointPlanner, forced_exact_value
from dav.latent_state import ScenarioNoise
from dav.scenarios import ScenarioConfig, make_scenario


def test_full_budget_counterexample():
    s, cfg = make_counterexample()
    # 每次验证或源恢复至少消耗 1 单位预算，3/2 足以覆盖完整预算树。
    forced = forced_exact_value(s, cfg, verification_depth=3)
    joint = JointPlanner(cfg, verification_depth=3, recovery_depth=2).decide(s)
    one_recovery = JointPlanner(cfg, verification_depth=2, recovery_depth=1).decide(s)
    assert forced == pytest.approx(4.52)
    assert joint.expected_total == pytest.approx(3.98)
    assert one_recovery.expected_total == pytest.approx(3.98)
    assert (joint.action_kind, joint.version_id) == ("verify", "B@v1")
    assert joint.expected_total < forced


def test_fail_state_immediate_recovery_positive_but_defer_better():
    s, cfg = make_counterexample()
    s.record_verification("B@v1", "fail")
    assert ExactBelief(s.graph, s.observations).marginal("A@v1") == pytest.approx(5/9)
    d = JointPlanner(cfg, verification_depth=1, recovery_depth=1).decide(s)
    values = {(e.action.kind, e.action.version_id): e.expected_total for e in d.ranking}
    assert d.baseline_cost == pytest.approx(20)
    assert values["recover", "B@v1"] == pytest.approx(143/9)
    assert values["recover", "A@v1"] == pytest.approx(10)
    assert values["verify", "A@v1"] == pytest.approx(29/3)
    assert (d.action_kind, d.version_id) == ("verify", "A@v1")
    assert s.observations == {"B@v1": "fail"}
    assert s.checkpoint().recovery_remaining == 2


def test_cross_node_recovery_without_direct_fail():
    s, cfg = make_counterexample(upstream_only=True)
    joint = JointPlanner(cfg, verification_depth=1, recovery_depth=1)
    restricted = JointPlanner(cfg, verification_depth=1, recovery_depth=1, failed_only=True)
    assert joint.decide(s).expected_total == pytest.approx(1.7)
    assert restricted.decide(s).expected_total == pytest.approx(4)
    s.record_verification("B@v1", "fail")
    d = joint.decide(s)
    assert (d.action_kind, d.version_id) == ("recover", "A@v1")
    assert d.expected_total == pytest.approx(6)
    assert "A@v1" not in s.observations


def test_h1_gain_identity():
    s, cfg = make_counterexample()
    comparison = ExactCostEstimator(cfg).estimate_many(s, ("B@v1",))
    fail = s.fork()
    fail.record_verification("B@v1", "fail")
    d = JointPlanner(cfg, verification_depth=0, recovery_depth=1).decide(fail)
    q = next(e.expected_total for e in d.ranking
             if e.action == JointAction("recover", "B@v1"))
    gain = .36*(d.baseline_cost-q)-.5
    assert comparison.candidates["B@v1"].marginal_reduction == pytest.approx(gain)
    assert gain > 0


def test_verify_does_not_recover_and_independent_recovery_preserves_old_evidence():
    s, cfg = make_counterexample()
    truth = {"A@v1": True, "B@v1": True}
    noise = ScenarioNoise(7)
    observed = execute_joint_action(s, JointAction("verify", "B@v1"), truth, noise)
    assert observed.observation == "fail" and observed.recovery is None
    assert observed.truth == truth and s.is_usable("B@v1")
    assert s.budgets.verification_remaining == 2
    assert s.budgets.recovery_remaining == 2
    recovered = execute_joint_action(s, JointAction("recover", "A@v1"), observed.truth, noise)
    assert recovered.observation == "recover"
    assert recovered.recovery.replacements == {"A@v1": "A@v2", "B@v1": "B@v2"}
    assert recovered.truth["A@v2"] is False
    assert s.observations == {"B@v1": "fail"}
    assert s.budgets.verification_remaining == 2
    assert s.budgets.recovery_remaining == 0
    assert not s.graph.check_lineage()
    assert list(s.graph.graph.predecessors("B@v2")) == ["A@v2"]


def test_infeasible_recovery_and_repeat_verify_rejected():
    s, cfg = make_counterexample()
    s.budgets.spend_recovery(2)
    assert recovery_candidates(s) == []
    truth = {"A@v1": True, "B@v1": True}
    with pytest.raises(ValueError):
        execute_joint_action(s, JointAction("recover", "A@v1"), truth, ScenarioNoise(1))
    execute_joint_action(s, JointAction("verify", "B@v1"), truth, ScenarioNoise(1))
    with pytest.raises(ValueError):
        execute_joint_action(s, JointAction("verify", "B@v1"), truth, ScenarioNoise(1))


def test_no_recovery_means_no_positive_information_value():
    s, cfg = make_counterexample()
    d = JointPlanner(cfg, verification_depth=3, recovery_depth=0).decide(s)
    assert d.action_kind == "stop"
    assert d.expected_total == pytest.approx(7.2)


@pytest.mark.parametrize("failed_only", [False, True])
def test_cached_and_uncached_are_exactly_equivalent(failed_only):
    s, cfg = make_scenario("diamond", ScenarioConfig(recovery_mode="derived",
                                                    verification_budget=3, recovery_budget=4))
    kwargs = dict(verification_depth=2, recovery_depth=1, failed_only=failed_only)
    a = JointPlanner(cfg, **kwargs).decide(s)
    b = JointPlanner(cfg, **kwargs, reuse_recovery=False).decide(s)
    assert (a.action_kind, a.version_id) == (b.action_kind, b.version_id)
    assert a.expected_total == pytest.approx(b.expected_total, abs=1e-10)
    assert {e.action:e.expected_total for e in a.ranking} == pytest.approx(
        {e.action:e.expected_total for e in b.ranking}, abs=1e-10)
    assert a.recovery_replays <= b.recovery_replays
    if not failed_only:
        assert a.recovery_replays < b.recovery_replays
    assert s.observations == {} and s.recovery_results == {}
    assert len(s.graph.versions) == 4


def test_recovery_branch_masses_and_observation_budgets():
    s, cfg = make_scenario("diamond", ScenarioConfig(recovery_mode="derived",
                                                    verification_budget=3, recovery_budget=4))
    v = "D0@v1"
    branches = list(recover_successors(s, v))
    assert math.fsum(p for p, *_ in branches) == pytest.approx(1)
    for _, child, outcome, _ in branches:
        assert child.budgets.verification_remaining == 3
        assert child.budgets.recovery_remaining == pytest.approx(4-outcome.recovery_spent)
    checks = list(verify_successors(s, v, ExactBelief(s.graph, s.observations)))
    assert math.fsum(p for p, *_ in checks) == pytest.approx(1)
    for _, child, label in checks:
        assert child.observations == {v: label}
        assert child.budgets.recovery_remaining == 4
        assert child.graph.versions == s.graph.versions


def test_limits_raise_without_silent_fallback():
    s, cfg = make_counterexample()
    with pytest.raises(ExactLimitExceeded):
        JointPlanner(cfg, max_search_states=1).decide(s)


def test_benchmark_counts_recovery_separately_from_verification():
    cfg = ScenarioConfig(intrinsic_error=1, propagation=1, recovery_mode="derived",
                         repair_success=1, recompute_success=1, residual_error=0,
                         replay_intrinsic=0, verification_budget=0, recovery_budget=10)
    rows, traces = run_benchmark(
        scenarios={"test": cfg}, topologies=("diamond",),
        policies=("no_verification", "joint_r1"), episodes=1, trace=True, seed=1)
    old, new = rows
    assert old["steps"] == new["steps"] == 0
    assert new["action_steps"] == new["independent_recoveries"] > 0
    assert new["recoveries_without_direct_fail"] == new["independent_recoveries"]
    assert new["rollouts"] == 0
    assert new["recovery_cost"] <= 10
    assert all(new[k] == 0 for k in ("true_positive", "false_positive", "true_negative", "false_negative"))
    assert new["total_cost"] < old["total_cost"]
    assert new["success"] == 1
    assert all(s["action_kind"] == "recover" for s in traces[1]["steps"])
    assert traces[0]["initial_truth"] == traces[1]["initial_truth"]
    assert len(summarize_benchmark(rows)) == 2
    json.dumps(traces, allow_nan=False)


def test_new_policies_are_opt_in():
    assert set(JOINT_POLICIES).issubset(AVAILABLE_POLICIES)
    assert set(JOINT_POLICIES).isdisjoint(BENCHMARK_POLICIES)
