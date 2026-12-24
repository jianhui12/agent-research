from itertools import product

import pytest

from dav.benchmark import run_benchmark, summarize_benchmark
from dav.exact_belief import ExactBelief, ExactLimitExceeded
from dav.experiment_policies import BENCHMARK_POLICIES, RISK_POLICIES
from dav.joint_actions import recovery_candidates, verify_successors
from dav.joint_planner import JointPlanner
from dav.policy import feasible_candidates
from dav.recovery_risk import estimate_recovery_risk
from dav.risk_joint_planner import RiskJointPlanner, RiskPlan, _choose_plan
from dav.scenarios import ScenarioConfig, make_scenario


def scenario(**kw):
    return ScenarioConfig(recovery_semantics="transactional", recovery_mode="derived", **kw)


def test_root_constraint_and_penalty():
    stop = RiskPlan("stop", None, 10., 0.)
    cheap = RiskPlan("recover", "a", 8., 2.)
    safe = RiskPlan("verify", "b", 8.2, .1, (("pass", None), ("fail", "a")))
    other = RiskPlan("recover", "c", 8.3, .2)
    plans = [other, safe, cheap]
    chosen, best, cap, frontier = _choose_plan(plans, stop, "adaptive", .1)
    assert (chosen, best, cap, frontier) == (safe, cheap, 8.2, (cheap, safe, stop))
    assert _choose_plan(plans, stop, "epsilon", .19)[0] == cheap
    assert _choose_plan(plans, stop, "epsilon", 2)[0] == stop
    assert _choose_plan(plans, stop, "eta", .1)[0] == cheap
    assert _choose_plan(plans, stop, "eta", .25)[0] == safe
    assert _choose_plan(plans, stop, "eta", 20)[0] == stop


def test_roundoff_cannot_buy_an_unnecessary_check():
    stop = RiskPlan("stop", None, 12., 0.)
    direct = RiskPlan("recover", "a", 9., .9808222638184645)
    redundant = RiskPlan("verify", "b", 9.25, .980822263818464)
    chosen, _, _, frontier = _choose_plan([redundant, direct], stop, "epsilon", .5)
    assert chosen == direct and redundant not in frontier


def all_plans(s, c):
    # Independent exhaustive search, with no dominance pruning or reuse of
    # recovery templates across distinct verification histories.
    def options(state):
        stop = JointPlanner(c, verification_depth=0, recovery_depth=0).decide(state)
        yield None, stop.baseline_cost, 0.
        for v in recovery_candidates(state):
            r = estimate_recovery_risk(state, v, c)
            yield v, r.expected_total, r.distribution.expected_degradation

    for v, q, d in options(s):
        yield ("recover" if v else "stop", v, ()), (q, d)
    for v in feasible_candidates(s):
        checks = list(verify_successors(s, v, ExactBelief(s.graph, s.observations)))
        for actions in product(*(options(child) for _, child, _ in checks)):
            q = c.lambda_v * s.graph.versions[v].verify_cost
            q += sum(b[0] * a[1] for b, a in zip(checks, actions))
            d = sum(b[0] * a[2] for b, a in zip(checks, actions))
            follow = tuple((b[2], a[0]) for b, a in zip(checks, actions))
            yield ("verify", v, follow), (q, d)


@pytest.mark.parametrize("topology", ["diamond", "fanout"])
def test_reconditioning_matches_all_contingent_plans(topology):
    s, c = make_scenario(topology, scenario(verification_budget=5, recovery_budget=10))
    s.record_verification("D0@v1", "pass")
    remaining = s.budgets.verification_remaining
    exhaustive = dict(all_plans(s, c))
    legacy = JointPlanner(c, verification_depth=1).decide(s)
    for method, param in [("eta", 0.), ("eta", .5), ("epsilon", .25), ("adaptive", .1)]:
        decision = RiskJointPlanner(c, method=method, parameter=param).decide(s)
        plan = decision.selected_plan
        assert decision.minimum_cost_plan.expected_total == pytest.approx(legacy.expected_total)
        assert exhaustive[plan.kind, plan.version_id, plan.continuation] == pytest.approx(
            (decision.expected_total, decision.expected_degradation))
        if method == "eta":
            assert plan.expected_total + param * plan.expected_degradation == pytest.approx(
                min(q + param*d for q, d in exhaustive.values()))
        else:
            assert plan.expected_total <= decision.cost_limit + 1e-12
            assert plan.expected_degradation == pytest.approx(
                min(d for q, d in exhaustive.values() if q <= decision.cost_limit + 1e-12))
        if plan.kind == "verify":
            assert len(set(dict(plan.continuation).values())) > 1
    assert s.observations == {"D0@v1": "pass"} and not s.recovery_results
    assert s.budgets.verification_remaining == remaining and s.budgets.recovery_remaining == 10


@pytest.mark.parametrize("method,value", [("eta", -1), ("epsilon", float("nan")),
                                          ("adaptive", 1.), ("eta", True), ("unknown", .1)])
def test_reject_invalid_parameters(method, value):
    _, c = make_scenario("diamond", scenario())
    with pytest.raises(ValueError):
        RiskJointPlanner(c, method=method, parameter=value)


def test_limits_and_no_possible_recovery():
    s, c = make_scenario("diamond", scenario())
    for limit in ("max_search_states", "max_total_replays", "max_recovery_replays"):
        with pytest.raises(ExactLimitExceeded):
            RiskJointPlanner(c, method="eta", parameter=.1, **{limit: 1}).decide(s)
    s, c = make_scenario("diamond", scenario(recovery_budget=0))
    decision = RiskJointPlanner(c, method="adaptive", parameter=.1).decide(s)
    assert decision.action_kind == "stop" and decision.expected_degradation == 0
    assert decision.cost_limit == decision.baseline_cost


def test_policies_opt_in_and_require_transactional():
    assert not set(RISK_POLICIES).intersection(BENCHMARK_POLICIES)
    with pytest.raises(ValueError, match="transactional"):
        run_benchmark(scenarios={"bad": ScenarioConfig()}, policies=["risk_joint_adaptive"])


def test_closed_loop_metrics_are_offline_and_keep_original_objective():
    rows, traces = run_benchmark(scenarios={"txn": scenario()}, topologies=["diamond"],
                                 policies=["joint_v1r1", *RISK_POLICIES],
                                 episodes=2, seed=55, trace=True)
    assert len(rows) == len(traces) == 2 * (1 + len(RISK_POLICIES))
    assert sum(r["transaction_commits"] for r in rows) > 0
    for r, t in zip(rows, traces):
        assert r["verification_cost"] <= 3 and r["recovery_cost"] <= 4
        assert r["total_cost"] == pytest.approx(r["error_loss"] + r["blocked_loss"]
                                              + .25*(r["verification_cost"] + r["recovery_cost"]))
        old = 20*sum(t["initial_truth"][z["logical_node_id"]+"@v1"] for z in t["targets"])
        assert r["realized_degradation"] - r["realized_improvement"] == r["error_loss"] - old
        ds = [step["recovery"]["commit_loss_delta"] for step in t["steps"]
              if step["recovery"] and step["recovery"]["transaction_status"] == "committed"]
        assert len(ds) == r["transaction_commits"]
        assert sum(x > 0 for x in ds) == r["harmful_commits"]
    group = [dict(rows[0], total_cost=i, transaction_commits=i, harmful_commits=int(i > 0))
             for i in range(21)]
    summary = summarize_benchmark(group)[0]
    assert summary["worst_5pct_mean_cost"] == 19.5
    assert summary["harmful_commit_rate"] == pytest.approx(20/210)


def test_risk_stop_is_distinct_from_unprofitable_rollback():
    s, c = make_scenario("diamond", ScenarioConfig(recovery_semantics="transactional",
                                                    verification_budget=0))
    decision = RiskJointPlanner(c, method="eta", parameter=10000).decide(s)
    assert decision.reason == "risk_stop" and decision.action_kind == "stop"
    assert decision.minimum_cost_plan.kind == "recover"
    s, c = make_scenario("diamond", scenario(repair_success=0, recompute_success=0))
    decision = RiskJointPlanner(c, method="eta", parameter=1).decide(s)
    assert decision.reason == "no_positive_gain"
    assert decision.expected_degradation == 0
    assert decision.minimum_cost_plan.kind == "stop"


def test_impossible_verification_labels_are_not_conditioned_on():
    s, c = make_scenario("diamond", scenario(intrinsic_error=0, propagation=0,
                                              sensitivity=1, specificity=1))
    decision = RiskJointPlanner(c, method="epsilon", parameter=.25).decide(s)
    assert decision.action_kind == "stop" and decision.expected_total == 0
