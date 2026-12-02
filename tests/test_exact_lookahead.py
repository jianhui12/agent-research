"""Hand-calculated horizon, adaptivity and conditional recovery tests."""
import json

import pytest

from dav.benchmark import run_benchmark
from dav.budget_manager import BudgetManager
from dav.exact_belief import ExactLimitExceeded
from dav.exact_cost_estimator import ExactCostEstimator
from dav.exact_lookahead import ExactHorizonPolicy, ExactTwoStepEstimator
from dav.graph import DependencyGraph
from dav.latent_state import ScenarioNoise
from dav.objective import ObjectiveConfig, TaskTarget
from dav.policy import AMCRPolicy, feasible_candidates
from dav.scenarios import ScenarioConfig
from dav.state import DAVState
from dav.transition import execute_verification


def artifact(g, name, *, p=0., verify=1., repair=1., residual=0.,
             recompute_success=1., metadata=None):
    g.add_logical_node(name)
    g.add_version(name, intrinsic_error_prob=p, verify_cost=verify,
                  repair_cost=repair, recompute_cost=repair,
                  verifier_sensitivity=1., verifier_specificity=1.,
                  repair_success_prob=1., recompute_success_prob=recompute_success,
                  repair_residual_error_prob=residual,
                  metadata={} if metadata is None else metadata)


def budget_case():
    g = DependencyGraph()
    for name, verify in (("A", 2), ("B", 3), ("C", 2)):
        artifact(g, name, p=1., verify=verify)
    state = DAVState(g, BudgetManager(4, 3))
    config = ObjectiveConfig(tuple(TaskTarget(n, w, 40)
                                  for n, w in (("A", 10), ("B", 15), ("C", 9))), 0, 0)
    return state, config


def information_case():
    g = DependencyGraph()
    artifact(g, "A", p=.2, verify=100, repair=0)
    artifact(g, "B", verify=1, repair=0)
    artifact(g, "C", verify=3, repair=0)
    g.record_execution("b", "compute", ["A@v1"], ["B@v1"])
    g.record_execution("c", "compute", ["A@v1"], ["C@v1"])
    state = DAVState(g, BudgetManager(4, 0))
    return state, ObjectiveConfig((TaskTarget("C", 20, 30),), 1, 0)


def retry_case(recovery_budget=4):
    g = DependencyGraph()
    artifact(g, "A", p=1.)
    artifact(g, "B", recompute_success=.5, metadata={"repair_mode": "replay"})
    g.record_execution("b", "compute", ["A@v1"], ["B@v1"])
    state = DAVState(g, BudgetManager(2, recovery_budget))
    return state, ObjectiveConfig((TaskTarget("B", 20, 30),), .25, .25)


def test_h1_and_h2_isolate_horizon_from_density_ranking():
    state, config = budget_case()
    density = AMCRPolicy(ExactCostEstimator(config)).decide(state)
    h1 = ExactHorizonPolicy(config, horizon=1).decide(state)
    h2 = ExactHorizonPolicy(config, horizon=2).decide(state)
    assert density.version_id == "A@v1"  # gain/cost 5, tied with B
    assert h1.version_id == "B@v1"      # absolute immediate gain 15
    assert h2.version_id == "A@v1"      # A then C: gain 19
    assert h2.comparison.baseline.expected_total == pytest.approx(34)
    assert h2.comparison.candidates["A@v1"].expected_total == pytest.approx(15)
    assert h2.comparison.candidates["B@v1"].expected_total == pytest.approx(19)
    assert h2.comparison.candidates["C@v1"].expected_total == pytest.approx(15)
    assert h2.comparison.continuations["A@v1"][0].second_action == "C@v1"


def test_information_value_requires_adaptive_second_action():
    state, config = information_case()
    h1 = ExactHorizonPolicy(config, horizon=1).decide(state)
    h2 = ExactHorizonPolicy(config, horizon=2).decide(state)
    assert h1.version_id == "C@v1"
    assert h1.comparison.candidates["B@v1"].marginal_reduction == pytest.approx(-1)
    assert h2.version_id == "B@v1"
    c = h2.comparison
    assert c.one_step_expected_total["B@v1"] == pytest.approx(5)
    assert c.candidates["B@v1"].expected_total == pytest.approx(1.6)
    assert c.candidates["B@v1"].marginal_reduction == pytest.approx(2.4)
    assert c.candidates["B@v1"].expected_verification_cost == pytest.approx(1.6)
    assert c.continuation_probability["B@v1"] == pytest.approx(.2)
    plan = {b.observation: b for b in c.continuations["B@v1"]}
    assert plan["pass"].probability == pytest.approx(.8)
    assert plan["pass"].second_action is None
    assert plan["fail"].probability == pytest.approx(.2)
    assert plan["fail"].second_action == "C@v1"


def test_terminal_restriction_applies_to_both_horizons():
    state, config = information_case()
    h2 = ExactHorizonPolicy(config, horizon=2, target_ids=("C",)).decide(state)
    assert h2.version_id == "C@v1"
    assert set(h2.comparison.candidates) == {"C@v1"}
    assert h2.comparison.candidates["C@v1"].expected_total == pytest.approx(3)
    assert all(b.second_action is None or b.second_action.startswith("C@")
               for b in h2.comparison.continuations["C@v1"])
    with pytest.raises(ValueError, match="outside target scope"):
        ExactTwoStepEstimator(config, target_ids=("C",)).estimate_many(state, ["B@v1"])


def test_new_version_eligible_and_costs_counted_once():
    g = DependencyGraph()
    artifact(g, "A", p=.5, residual=.5)
    state = DAVState(g, BudgetManager(2, 2))
    config = ObjectiveConfig((TaskTarget("A", 20, 30),), .25, .25)
    c = ExactTwoStepEstimator(config).estimate_many(state, ["A@v1"])
    a = c.candidates["A@v1"]
    assert c.baseline.expected_total == pytest.approx(10)
    assert c.one_step_expected_total["A@v1"] == pytest.approx(5.375)
    assert a.expected_error_loss == pytest.approx(2.5)
    assert a.expected_verification_cost == pytest.approx(1.5)
    assert a.expected_recovery_cost == pytest.approx(.75)
    assert a.expected_total == pytest.approx(3.0625)
    assert a.probability_any_blocked == 0
    assert a.fail_probability == pytest.approx(.5)
    plan = {b.observation: b for b in c.continuations["A@v1"]}
    assert plan["pass"].second_action is None
    assert plan["fail"].second_action == "A@v2"
    assert plan["fail"].verification_remaining == 1


def test_h2_equals_h1_when_only_one_verification_is_affordable():
    state, config = budget_case()
    state.budgets.spend_verification(2)
    candidates = feasible_candidates(state)
    a = ExactCostEstimator(config).estimate_many(state, candidates)
    b = ExactTwoStepEstimator(config).estimate_many(state, candidates)
    assert a.baseline == b.baseline
    for v in candidates:
        assert b.candidates[v].expected_total == pytest.approx(a.candidates[v].expected_total)
        assert b.continuation_probability[v] == 0


def test_h2_uses_remaining_recovery_budget_not_reset_budget():
    g = DependencyGraph()
    artifact(g, "A", p=.5, residual=.5)
    state = DAVState(g, BudgetManager(2, 1))
    config = ObjectiveConfig((TaskTarget("A", 20, 30),), .25, .25)
    c = ExactTwoStepEstimator(config).estimate_many(state, ["A@v1"])
    assert c.candidates["A@v1"].expected_total == pytest.approx(5.375)
    assert c.continuation_probability["A@v1"] == 0


def test_repeated_operational_failure_is_conditional_not_a_fresh_coin():
    state, config = retry_case()
    exact = ExactCostEstimator(config)
    branches = list(exact.successors(state, "B@v1"))
    assert len(branches) == 2
    failed = next(s for p, s, label, r, n in branches
                  if r.events[0].outcome == "failed")
    assert failed.recovery_results[("recompute", "B@v1")] is False
    assert failed.recovery_uniform("recompute", "B@v1", lambda a, v: 0.) >= .5
    second = list(exact.successors(failed, "A@v1"))
    assert len(second) == 1
    p, successor, label, recovery, n = second[0]
    assert p == pytest.approx(1)
    assert successor.recovery_results[("recompute", "B@v1")] is False
    assert not successor.is_usable("B@v1")
    assert recovery.events[-1].outcome == "failed"
    assert state.recovery_results == {}


def test_budget_skipped_operation_does_not_reveal_noise():
    state, config = retry_case(recovery_budget=0)
    branches = list(ExactCostEstimator(config).successors(state, "B@v1"))
    assert len(branches) == 1
    _, successor, _, recovery, _ = branches[0]
    assert recovery.events[0].outcome == "budget_exhausted"
    assert successor.recovery_results == {}


def test_actual_transition_records_and_reuses_recovery_observation():
    state, config = retry_case()
    seed = next(s for s in range(100)
                if ScenarioNoise(s).recovery_uniform("recompute", "B@v1") >= .5)
    noise = ScenarioNoise(seed)
    first = execute_verification(state, "B@v1",
                                 {"A@v1": True, "B@v1": True}, noise)
    assert state.recovery_results[("recompute", "B@v1")] is False
    # Even a different hypothetical seed must respect the observed result.
    other = next(s for s in range(100)
                 if ScenarioNoise(s).recovery_uniform("recompute", "B@v1") < .5)
    second = execute_verification(state, "A@v1", first.truth, ScenarioNoise(other))
    assert second.recovery.events[-1].outcome == "failed"
    assert state.recovery_results[("recompute", "B@v1")] is False


def test_h2_is_deterministic_nonmutating_and_dominates_h1_action_value():
    state, config = information_case()
    before = state.fork()
    candidates = feasible_candidates(state)
    estimator = ExactTwoStepEstimator(config)
    c = estimator.estimate_many(state, candidates)
    assert c == estimator.estimate_many(state, candidates + candidates)
    h1 = ExactCostEstimator(config).estimate_many(state, candidates)
    for v in candidates:
        assert c.one_step_expected_total[v] == pytest.approx(h1.candidates[v].expected_total)
        assert c.candidates[v].expected_total <= h1.candidates[v].expected_total + 1e-10
        assert sum(b.probability for b in c.continuations[v]) == pytest.approx(1)
    assert state.graph.versions == before.graph.versions
    assert state.graph.executions == before.graph.executions
    assert state.observations == before.observations
    assert state.recovery_results == before.recovery_results
    assert state.checkpoint() == before.checkpoint()


def test_h2_explicit_search_limit_no_silent_approximation():
    state, config = information_case()
    with pytest.raises(ExactLimitExceeded, match="first-stage successors"):
        ExactTwoStepEstimator(config, max_successors=1).estimate_many(state, ["B@v1"])


def test_stop_available_at_both_horizons():
    g = DependencyGraph()
    artifact(g, "A")
    state = DAVState(g, BudgetManager(2, 2))
    config = ObjectiveConfig((TaskTarget("A", 20, 30),), .25, .25)
    for h in (1, 2):
        d = ExactHorizonPolicy(config, horizon=h).decide(state)
        assert d.version_id is None
        assert d.reason == "no_positive_gain"


def test_opt_in_horizon_policies_integrate_with_paired_benchmark():
    from dav.experiment_policies import BENCHMARK_POLICIES
    assert len(BENCHMARK_POLICIES) == 17
    policies = ("amcr_exact", "exact_h1", "exact_h2",
                "terminal_amcr_exact", "terminal_exact_h1", "terminal_exact_h2")
    rows, traces = run_benchmark(
        scenarios={"derived": ScenarioConfig(recovery_mode="derived")},
        topologies=("diamond",), policies=policies,
        episodes=1, seed=44, rollouts=8, trace=True)
    assert len(rows) == len(traces) == 6
    assert all(t["initial_truth"] == traces[0]["initial_truth"] for t in traces)
    for row, trace in zip(rows, traces):
        assert row["rollouts"] == 0
        assert row["verification_cost"] <= 3
        assert row["recovery_cost"] <= 4
        json.dumps(trace, allow_nan=False)
        for step in trace["steps"]:
            if row["policy"].startswith("terminal"):
                assert step["version_id"].startswith("D3@")
            if row["policy"].endswith("h2"):
                comparison = step["decision"]["comparison"]
                assert comparison["horizon"] == 2
                assert comparison["rollouts"] == 0
                assert comparison["continuations"]
                if row["policy"].startswith("terminal"):
                    for plan in comparison["continuations"].values():
                        assert all(b["second_action"] is None
                                   or b["second_action"].startswith("D3@") for b in plan)
