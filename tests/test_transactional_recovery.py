"""Atomic operation-level recovery and exact planning under the same semantics."""
from dataclasses import replace
import math

import pytest

from dav.benchmark import run_benchmark, summarize_benchmark
from dav.budget_manager import BudgetManager
from dav.efficient_joint_planner import EfficientJointPlanner
from dav.exact_belief import ExactBelief
from dav.exact_cost_estimator import ExactCostEstimator, _expected_objective
from dav.exact_lookahead import ExactTwoStepEstimator
from dav.graph import DependencyGraph
from dav.joint_actions import JointAction, execute_joint_action, recover_successors
from dav.joint_planner import JointPlanner
from dav.latent_state import ScenarioNoise
from dav.models import NodeStatus
from dav.objective import ObjectiveConfig, TaskTarget
from dav.recovery_engine import RecoveryEngine
from dav.scenarios import ScenarioConfig, make_scenario
from dav.state import DAVState
from dav.transition import execute_verification


def chain(*, semantics="transactional", budget=2, a_success=.8, b_success=.5):
    g = DependencyGraph()
    g.add_logical_node("A")
    g.add_version("A", value={"old": True}, intrinsic_error_prob=.5,
                  repair_success_prob=a_success, repair_residual_error_prob=0)
    g.add_logical_node("B")
    g.add_version("B", intrinsic_error_prob=0, recompute_success_prob=b_success,
                  recompute_intrinsic_error_prob=0)
    g.record_execution("initial", "compute", ("A@v1",), ("B@v1",),
                       edge_metadata={("A@v1", "B@v1"): {"propagation_prob": 1}})
    return DAVState(g, BudgetManager(3, budget), recovery_semantics=semantics), ObjectiveConfig(
        (TaskTarget("B", 20, 30),), lambda_v=.25, lambda_r=.25)


def assert_same_graph(left, right):
    assert left.versions == right.versions
    assert left.logical_nodes == right.logical_nodes
    assert left.executions == right.executions
    assert list(left.graph.nodes(data=True)) == list(right.graph.nodes(data=True))
    assert list(left.graph.edges(data=True)) == list(right.graph.edges(data=True))
    assert left.nodes is left.versions
    left.validate_graph()


def recover(state, *, draw, repair=lambda old: "new", recompute=lambda node, parents: "new"):
    out = RecoveryEngine(state.graph, state.budgets, success_uniform=draw,
                         recovery_semantics=state.recovery_semantics).recover(
        "A@v1", repair, recompute)
    return out


@pytest.mark.parametrize("budget,draw,spent,discarded,failed_outcome", [
    (2, lambda a, v: .9 if v == "A@v1" else 0, 1, 0, "failed"),
    (2, lambda a, v: .9 if v == "B@v1" else 0, 2, 1, "failed"),
    (1, lambda a, v: 0, 1, 1, "budget_exhausted"),
    (0, lambda a, v: 0, 0, 0, "budget_exhausted"),
])
def test_rollback_preserves_graph_and_charges_budget(budget, draw, spent, discarded, failed_outcome):
    s, _ = chain(budget=budget)
    s.record_verification("B@v1", "fail")
    before = s.fork()
    # Mutating the candidate payload must not mutate the original graph.
    def edit(old):
        old.value["old"] = False
        assert s.graph.versions["A@v1"].value == {"old": True}
        return "new"
    outcome = recover(s, draw=draw, repair=edit)
    assert outcome.transaction_status == "rolled_back"
    assert not outcome.success and not outcome.replacements and not outcome.blocked
    assert len(outcome.discarded_replacements) == discarded
    assert outcome.recovery_spent == spent
    assert s.budgets.recovery_remaining == budget - spent
    assert s.budgets.verification_remaining == before.budgets.verification_remaining
    assert s.observations == before.observations
    assert all(e.new_version_id is None for e in outcome.events)
    assert any(e.outcome == failed_outcome for e in outcome.events)
    assert_same_graph(s.graph, before.graph)


def test_success_commit_matches_legacy_graph_but_keeps_history_and_budget():
    txn, _ = chain()
    destructive, _ = chain(semantics="destructive")
    for s in (txn, destructive):
        s.record_verification("B@v1", "fail")
    o = recover(txn, draw=lambda a, v: 0)
    legacy = recover(destructive, draw=lambda a, v: 0)
    assert o.transaction_status == "committed"
    assert o.success and o.replacements == legacy.replacements
    assert o.events == legacy.events
    assert o.recovery_spent == legacy.recovery_spent == 2
    assert_same_graph(txn.graph, destructive.graph)
    assert txn.observations == {"B@v1": "fail"}
    assert txn.graph.versions["B@v2"].status == NodeStatus.UNVERIFIED
    assert txn.is_usable("B@v2") and not txn.is_usable("B@v1")


def test_callback_exception_rolls_back_not_refunds():
    s, _ = chain()
    before = s.fork()
    def bad(node, parents):
        raise RuntimeError("tool did not complete")
    o = recover(s, draw=lambda a,v: 0, recompute=bad)
    assert o.transaction_status == "rolled_back"
    assert o.events[-1].reason == "RuntimeError"
    assert s.budgets.recovery_remaining == 0
    assert_same_graph(s.graph, before.graph)


def test_exact_recovery_probability_and_cost_analytic():
    s, cfg = chain()
    branches = list(recover_successors(s, "A@v1"))
    assert math.fsum(p for p, *_ in branches) == pytest.approx(1)
    committed = [(p, child, o) for p, child, o, _ in branches if o.success]
    assert len(committed) == 1 and committed[0][0] == pytest.approx(.4)
    assert sum(p*o.recovery_spent for p, _, o, _ in branches) == pytest.approx(1.8)
    for p, child, o, _ in branches:
        if not o.success:
            assert_same_graph(s.graph, child.graph)
            assert o.transaction_status == "rolled_back"
            assert child.is_usable("B@v1")
            # Operation evidence persists, although no candidate versions do.
            assert child.recovery_results
            assert not all(child.recovery_results.values())
    weighted = sum(p*_expected_objective(child, cfg, s.checkpoint(),
                    ExactBelief(child.graph, child.observations)).total
                   for p, child, o, _ in branches)
    assert weighted == pytest.approx(.6*10 + .25*1.8)
    planner = JointPlanner(cfg, verification_depth=0, recovery_depth=1)
    q = next(e.expected_total for e in planner.decide(s).ranking
             if e.action == JointAction("recover", "A@v1"))
    assert q == pytest.approx(weighted)
    forced = ExactCostEstimator(cfg).estimate_many(s, ["A@v1"]).candidates["A@v1"]
    assert forced.expected_total == pytest.approx(.25 + .5*(.6*20 + .25*1.8))
    assert forced.expected_blocked_loss == 0


def test_real_execution_rollback_matches_exact_branch_and_retains_observations():
    s, cfg = chain(a_success=1, b_success=0, budget=4)
    truth = {"A@v1": True, "B@v1": True}
    s.record_verification("B@v1", "fail")
    old = s.fork()
    result = execute_joint_action(s, JointAction("recover", "A@v1"), truth, ScenarioNoise(11))
    assert result.recovery.transaction_status == "rolled_back"
    assert result.truth == truth
    assert_same_graph(s.graph, old.graph)
    assert s.observations == old.observations
    assert s.recovery_results == {("repair", "A@v1"): True, ("recompute", "B@v1"): False}
    # Replanning conditions on the original event keys, not a fresh retry.
    branches = list(recover_successors(s, "A@v1"))
    assert len(branches) == 1 and branches[0][0] == 1
    assert branches[0][2].transaction_status == "rolled_back"
    assert all(child.recovery_results == s.recovery_results for _, child, _, _ in branches)


def test_forced_fail_uses_same_transaction_semantics():
    s, _ = chain(a_success=1, b_success=0)
    truth = {"A@v1": True, "B@v1": True}
    tr = execute_verification(s, "A@v1", truth, ScenarioNoise(7))
    assert tr.observation == "fail"
    assert tr.recovery.transaction_status == "rolled_back"
    assert tr.truth == truth
    assert s.is_usable("A@v1") and s.is_usable("B@v1")
    assert s.observations == {"A@v1": "fail"}
    assert s.budgets.recovery_remaining == 0


@pytest.mark.parametrize("failed_only", [False, True])
def test_memoized_and_uncached_planning_equal_with_rollback(failed_only):
    s, cfg = chain()
    args = dict(verification_depth=2, recovery_depth=1, failed_only=failed_only)
    a = EfficientJointPlanner(cfg, bound_pruning=False, **args).decide(s)
    b = JointPlanner(cfg, reuse_recovery=False, **args).decide(s)
    assert (a.action_kind, a.version_id) == (b.action_kind, b.version_id)
    assert a.expected_total == pytest.approx(b.expected_total)
    assert {e.action:e.expected_total for e in a.ranking} == pytest.approx(
        {e.action:e.expected_total for e in b.ranking})
    if a.continuations:
        assert sum(c.probability for c in a.continuations) == pytest.approx(1)
        assert sum(c.probability*(c.immediate_cost+c.continuation_cost)
                   for c in a.continuations) == pytest.approx(a.expected_total)


def test_h2_and_perfect_information_bound_work_with_rollback():
    s, cfg = chain()
    base = ExactCostEstimator(cfg).estimate_many(s, ["A@v1"]).candidates["A@v1"]
    h2 = ExactTwoStepEstimator(cfg).estimate_many(s, ["A@v1"])
    assert h2.candidates["A@v1"].expected_total <= base.expected_total
    assert math.fsum(b.probability for b in h2.continuations["A@v1"]) == pytest.approx(1)
    assert any(b.transaction_status == "rolled_back" for b in h2.continuations["A@v1"])
    a = EfficientJointPlanner(cfg, bound_pruning=True).decide(s)
    b = EfficientJointPlanner(cfg, bound_pruning=False).decide(s)
    assert a.expected_total == pytest.approx(b.expected_total)
    assert a.version_id == b.version_id


def test_shared_factorial_benchmark_initial_world_and_transaction_metrics():
    base = ScenarioConfig(intrinsic_error=1, propagation=1, sensitivity=1, specificity=1,
                          recovery_mode="derived", repair_success=1, recompute_success=0,
                          verification_budget=3, recovery_budget=4)
    rows, traces = run_benchmark(
        scenarios={"old": base, "txn": replace(base, recovery_semantics="transactional")},
        topologies=("diamond",), policies=("terminal_exact_h1", "exact_h1", "joint_v1r1"),
        episodes=1, seed=10, trace=True)
    assert len(rows) == len(traces) == 6
    assert len({(r["environment_seed"], r["graph_seed"], r["planner_seed"]) for r in rows}) == 1
    assert all(t["initial_truth"] == traces[0]["initial_truth"] for t in traces)
    assert all(t["initial_edges"] == traces[0]["initial_edges"] for t in traces)
    for r,t in zip(rows,traces):
        recoveries = [a["recovery"] for a in t["steps"] if a["recovery"]]
        assert r["transaction_rollbacks"] == sum(o["transaction_status"] == "rolled_back" for o in recoveries)
        assert r["rollback_recovery_cost"] == sum(o["spent"] for o in recoveries if o["transaction_status"] == "rolled_back")
        if r["recovery_semantics"] == "transactional":
            assert r["blocked_loss"] == 0
            assert r["completion_rate"] == 1
    assert len(summarize_benchmark(rows)) == 6


def test_invalid_semantics_is_rejected():
    with pytest.raises(ValueError):
        ScenarioConfig(recovery_semantics="unknown")


@pytest.mark.parametrize("env,graph,actions,old_j,txn_j,status", [
    # Fixed-action reproductions of seed49 regression episodes, not tuned
    # policy outcomes. The original operation keys and costs are unchanged.
    (7914462562096519371, 13144179751799952896,
     ("D11", "D6", "D10", "D4", "D7"), 91.75, 41.75, "rolled_back"),
    (5767082326706745339, 17000529173091702172,
     ("D11", "D10", "D7", "D7"), 91.5, 61.5, "rolled_back"),
    (6491050249253168795, 18172399503043045439,
     ("D10", "D9", "D4", "D0", "D8"), 62.25, 62.25, "committed"),
    (2520293943543327452, 3398997850986180242,
     ("D10", "D6", "D4", "D2", "D8", "D5"), 3., 3., "committed"),
])
def test_seed49_fixed_action_counterfactuals(env, graph, actions, old_j, txn_j, status):
    import random
    from dav.joint_sampler import sample_prior_world
    from dav.objective import evaluate_realized
    records = []
    for semantics, expected in (("destructive", old_j), ("transactional", txn_j)):
        s, cfg = make_scenario("random_dag", ScenarioConfig(
            recovery_mode="derived", recovery_semantics=semantics,
            verification_budget=5, recovery_budget=10), graph_seed=graph)
        rng = random.Random(env)
        truth_seed, _, noise_seed = (rng.getrandbits(64) for _ in range(3))
        truth = sample_prior_world(s.graph, seed=truth_seed)
        noise = ScenarioNoise(noise_seed)
        for i, v in enumerate(actions):
            act = JointAction("recover" if i == len(actions)-1 else "verify", v+"@v1")
            transition = execute_joint_action(s, act, truth, noise)
            truth = transition.truth
        o = evaluate_realized(s, cfg, truth)
        assert o.total == pytest.approx(expected)
        if semantics == "transactional":
            assert transition.recovery.transaction_status == status
            assert o.blocked_loss == 0
        records.append(o)
    assert records[0].recovery_cost == records[1].recovery_cost
    assert records[0].verification_cost == records[1].verification_cost
