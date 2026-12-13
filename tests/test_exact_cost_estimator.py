"""Analytical and cross-implementation checks for exact one-step action values."""
import pytest

from dav.budget_manager import BudgetManager
from dav.cost_estimator import MonteCarloCostEstimator
from dav.exact_belief import ExactBelief, ExactLimitExceeded
from dav.exact_cost_estimator import ExactCostEstimator
from dav.graph import DependencyGraph
from dav.joint_sampler import PosteriorSamplingError, sample_joint_posterior
from dav.objective import ObjectiveConfig, TaskTarget
from dav.policy import AMCRPolicy
from dav.scenarios import ScenarioConfig, make_scenario
from dav.state import DAVState


def single(*, recovery_budget=3, p=0.4, sen=0.9, spe=0.8,
           repair_success=0.75, residual=0.1):
    g = DependencyGraph()
    g.add_logical_node("A")
    g.add_version("A", intrinsic_error_prob=p, verifier_sensitivity=sen,
                  verifier_specificity=spe, repair_success_prob=repair_success,
                  repair_residual_error_prob=residual, verify_cost=2, repair_cost=3)
    return DAVState(g, BudgetManager(2, recovery_budget)), ObjectiveConfig(
        (TaskTarget("A", 20, 30),), lambda_v=0.25, lambda_r=0.25)


def test_single_node_analytic_expected_cost():
    state, config = single()
    estimator = ExactCostEstimator(config)
    comparison = estimator.estimate_many(state, ["A@v1"])
    a = comparison.candidates["A@v1"]
    assert comparison.baseline.expected_total == pytest.approx(8)
    # P(FAIL)=.48, P(error and PASS)=.04. On FAIL, operation succeeds
    # with .75 and new error risk .1; otherwise blocked loss is 30.
    assert a.fail_probability == pytest.approx(.48)
    assert a.expected_error_loss == pytest.approx(.8 + .48*.75*.1*20)
    assert a.expected_blocked_loss == pytest.approx(.48*.25*30)
    assert a.probability_any_blocked == pytest.approx(.48*.25)
    assert a.expected_verification_cost == pytest.approx(2)
    assert a.expected_recovery_cost == pytest.approx(.48*3)
    assert a.expected_total == pytest.approx(5.98)
    assert a.marginal_reduction == pytest.approx(2.02)
    assert a.standard_error == a.paired_gain_standard_error == 0
    assert comparison.rollouts == 0
    assert comparison.posterior_effective_samples is None
    assert comparison.recovery_paths == {"A@v1": 2}
    assert comparison.recovery_replays == {"A@v1": 3}
    assert estimator.estimate(state, None) == pytest.approx(8)
    assert estimator.estimate(state, "A@v1") == pytest.approx(5.98)


def test_unaffordable_recovery_prices_blocking_not_free_repair():
    state, config = single(recovery_budget=2)
    c = ExactCostEstimator(config).estimate_many(state, ["A@v1"])
    a = c.candidates["A@v1"]
    assert a.expected_total == pytest.approx(.8 + .48*30 + .5)
    assert a.expected_recovery_cost == 0
    assert a.probability_any_blocked == pytest.approx(.48)
    assert c.recovery_paths["A@v1"] == 1
    assert AMCRPolicy(ExactCostEstimator(config)).decide(state).version_id is None


@pytest.mark.parametrize("topology", ["chain", "diamond", "fanout", "multi_output"])
def test_variable_elimination_matches_joint_enumeration(topology):
    state, _ = make_scenario(topology, ScenarioConfig())
    ids = list(state.graph.versions)
    evidence = {ids[0]: "pass", ids[-1]: "fail"}
    belief = ExactBelief(state.graph, evidence)
    posterior = sample_joint_posterior(state.graph, evidence, method="exact",
                                       max_exact_events=30)
    assert belief.log_evidence_probability == pytest.approx(posterior.log_evidence_probability)
    for v in ids:
        assert belief.marginal(v) == pytest.approx(posterior.marginal(v), abs=1e-12)


def test_diamond_common_ancestor_and_historical_evidence():
    g = DependencyGraph()
    for name in ("A", "B", "C", "D"):
        g.add_logical_node(name)
        g.add_version(name, intrinsic_error_prob=.5 if name == "A" else 0,
                      verifier_sensitivity=.9, verifier_specificity=.9)
    g.record_execution("b", "compute", ["A@v1"], ["B@v1"])
    g.record_execution("c", "compute", ["A@v1"], ["C@v1"])
    g.record_execution("d", "compute", ["B@v1", "C@v1"], ["D@v1"])
    assert ExactBelief(g, {}).marginal("D@v1") == pytest.approx(.5)
    g.add_version("D", intrinsic_error_prob=0, make_current=False)
    g.record_execution("d2", "recompute", ["B@v1", "C@v1"], ["D@v2"])
    g.supersede_version("D@v1", "D@v2")
    belief = ExactBelief(g, {"D@v1": "pass"})
    assert belief.marginal("A@v1") == pytest.approx(.1)
    assert belief.marginal("D@v2") == pytest.approx(.1)


def fork_state(budget):
    g = DependencyGraph()
    for n in ("A", "B", "C"):
        g.add_logical_node(n)
        g.add_version(n, intrinsic_error_prob=1 if n == "A" else 0,
                      repair_residual_error_prob=0, repair_success_prob=1,
                      recompute_success_prob=.5, verify_cost=1,
                      repair_cost=1, recompute_cost=1)
    for n in ("B", "C"):
        g.record_execution(n, "compute", ["A@v1"], [n + "@v1"])
    return DAVState(g, BudgetManager(1, budget)), ObjectiveConfig(
        (TaskTarget("B", 20, 30), TaskTarget("C", 20, 30)), .25, .25)


@pytest.mark.parametrize("budget,blocked,probability,spend,paths", [
    (3, 30, .75, 3, 4), (2, 45, 1, 2, 2), (0, 60, 1, 0, 1),
])
def test_partial_recovery_and_budget_branching(budget, blocked, probability, spend, paths):
    state, config = fork_state(budget)
    c = ExactCostEstimator(config).estimate_many(state, ["A@v1"])
    a = c.candidates["A@v1"]
    assert c.baseline.expected_total == pytest.approx(40)
    assert a.expected_error_loss == 0
    assert a.expected_blocked_loss == pytest.approx(blocked)
    assert a.expected_recovery_cost == pytest.approx(spend)
    assert a.probability_any_blocked == pytest.approx(probability)
    assert a.expected_total == pytest.approx(blocked + .25*(1+spend))
    assert c.recovery_paths["A@v1"] == paths


@pytest.mark.parametrize("mode,loss", [("acquire", 0), ("derived", 20)])
def test_exact_terminal_replay_preserves_upstream_errors(mode, loss):
    cfg = ScenarioConfig(recovery_mode=mode, intrinsic_error=1, propagation=1,
                         sensitivity=1, specificity=1, repair_success=1,
                         recompute_success=1, residual_error=0, replay_intrinsic=0)
    state, config = make_scenario("chain", cfg)
    a = ExactCostEstimator(config).estimate_many(state, ["D5@v1"]).candidates["D5@v1"]
    assert a.expected_error_loss == pytest.approx(loss)
    assert a.expected_blocked_loss == 0
    assert a.expected_total == pytest.approx(loss + .75)


def test_exact_is_deterministic_and_nonmutating():
    state, config = single()
    estimator = ExactCostEstimator(config)
    before = state.fork()
    a = estimator.estimate_many(state, ["A@v1", "A@v1"])
    assert a == estimator.estimate_many(state, ["A@v1"])
    assert state.graph.versions == before.graph.versions
    assert state.graph.executions == before.graph.executions
    assert state.checkpoint() == before.checkpoint()
    assert state.observations == before.observations
    state.record_verification("A@v1", "pass")
    with pytest.raises(ValueError):
        estimator.estimate_many(state, ["A@v1"])


def test_impossible_evidence_and_limits_are_explicit():
    state, config = single(p=0, sen=1, spe=1)
    with pytest.raises(PosteriorSamplingError):
        ExactBelief(state.graph, {"A@v1": "fail"}).marginal("A@v1")
    state, config = single()
    with pytest.raises(ExactLimitExceeded):
        ExactCostEstimator(config, max_recovery_replays=1).estimate_many(state, ["A@v1"])
    state, config = fork_state(3)
    with pytest.raises(ExactLimitExceeded):
        ExactCostEstimator(config, max_factor_variables=1).estimate_many(state, ["A@v1"])


def test_monte_carlo_agrees_with_analytic_reference_within_sampling_error():
    state, config = single()
    exact = ExactCostEstimator(config).estimate_many(state, ["A@v1"]).candidates["A@v1"]
    mc = MonteCarloCostEstimator(config, rollouts=2048, seed=25).estimate_many(
        state, ["A@v1"]).candidates["A@v1"]
    # Fixed seed, deliberately generous tolerance; analytical tests above
    # establish the exact value independently of the stochastic implementation.
    assert abs(mc.expected_total-exact.expected_total) <= 5*mc.standard_error + 1e-8
    assert abs(mc.marginal_reduction-exact.marginal_reduction) <= 5*mc.paired_gain_standard_error + 1e-8


def test_benchmark_exact_policies_are_opt_in_and_paired():
    from dav.benchmark import run_benchmark
    from dav.experiment_policies import BENCHMARK_POLICIES, AVAILABLE_POLICIES, JOINT_POLICIES
    assert len(BENCHMARK_POLICIES) == 17
    assert set(AVAILABLE_POLICIES) - set(BENCHMARK_POLICIES) - set(JOINT_POLICIES) == {
        "amcr_exact", "terminal_amcr_exact", "exact_h1", "exact_h2",
        "terminal_exact_h1", "terminal_exact_h2"}
    rows, traces = run_benchmark(
        scenarios={"derived": ScenarioConfig(recovery_mode="derived")},
        topologies=("diamond",), policies=("amcr_exact", "terminal_amcr_exact"),
        episodes=2, rollouts=8, seed=44, trace=True)
    assert len(rows) == len(traces) == 4
    assert all(r["rollouts"] == 0 for r in rows)
    for i in (0, 2):
        assert traces[i]["initial_truth"] == traces[i+1]["initial_truth"]
    for row, trace in zip(rows, traces):
        assert row["verification_cost"] <= 3
        assert row["recovery_cost"] <= 4
        for s in trace["steps"]:
            c = s["decision"]["comparison"]
            assert c["posterior_method"] == "exact_variable_elimination"
            assert c["rollouts"] == 0
            assert "recovery_paths" in c
            if row["policy"] == "terminal_amcr_exact":
                assert s["version_id"].startswith("D3@")


def test_zero_probability_fail_does_not_enumerate_recovery():
    state, config = single(p=0, sen=1, spe=1)
    comparison = ExactCostEstimator(config).estimate_many(state, ["A@v1"])
    a = comparison.candidates["A@v1"]
    assert a.expected_total == pytest.approx(.5)
    assert a.fail_probability == 0
    assert comparison.recovery_paths["A@v1"] == 0
    assert comparison.recovery_replays["A@v1"] == 0


def test_same_state_audit_does_not_change_mc_decisions(capsys):
    from dav.exact_diagnostic import AuditPolicy
    from dav.simulator import SyntheticSimulator
    state, config = single()
    regular = AMCRPolicy(MonteCarloCostEstimator(config, rollouts=16, seed=4))
    audit = AuditPolicy(config, planner_seed=4, rollouts=16,
                        posterior_samples=5000, drive="mc")
    sim = SyntheticSimulator(config)
    a = sim.run(state, regular, seed=9)
    b = sim.run(state, audit, seed=9)
    assert a.objective == b.objective
    assert a.final_truth == b.final_truth
    assert a.steps == b.steps
    assert "exact gain" in capsys.readouterr().out
