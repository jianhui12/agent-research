import pytest

from dav.joint_recheck import RecheckPlanner
from dav.risk_joint_planner import RiskJointPlanner
from dav.budget_manager import BudgetManager
from dav.graph import DependencyGraph
from dav.objective import ObjectiveConfig, TaskTarget
from dav.state import DAVState
from dav.joint_planner import JointPlanner


def toy(p, *, recovery=2, success=1., sensitivity=.9, specificity=.9, residual=.1):
    graph = DependencyGraph()
    graph.add_logical_node("X")
    graph.add_version("X", intrinsic_error_prob=p, verifier_sensitivity=sensitivity,
                      verifier_specificity=specificity, repair_success_prob=success,
                      repair_residual_error_prob=residual, verify_cost=1, repair_cost=1)
    state = DAVState(graph, BudgetManager(1, recovery), recovery_semantics="transactional")
    return state, ObjectiveConfig((TaskTarget("X", 20, 30),), lambda_v=.25, lambda_r=.25)


from fractions import Fraction as F
from functools import lru_cache


@lru_cache(None)
def oracle(p, v, r):
    options = {"stop": 20*p}
    if r:
        options["recover"] = F(1, 4) + min(oracle(F(1, 10), v, r-1).values())
    if v:
        f = (1+8*p)/10
        fail = min(oracle(9*p/(10*f), 0, r).values())
        passed = min(oracle(p/(10*(1-f)), 0, r).values())
        options["verify"] = F(1, 4) + f*fail + (1-f)*passed
    return options


@pytest.mark.parametrize("p", [F(3,20), F(63,380), F(1,4)])
def test_counterexample_against_fraction_recursion_and_exact_search(p):
    s, c = toy(float(p))
    for depth in (1, 2):
        ref = JointPlanner(c, verification_depth=1, recovery_depth=depth).decide(s)
        values = oracle(p, 1, depth)
        for e in ref.ranking:
            assert e.expected_total == pytest.approx(float(values[e.action.kind]))
    d = RecheckPlanner(c).decide(s)
    assert d.expected_total == pytest.approx(float(min(values.values())))
    assert d.recheck.information_gain == pytest.approx(1.145)
    assert d.recheck.blind_gain == pytest.approx(0)
    assert d.recheck.available == ("X@v2",)
    assert d.action_kind == ("recover" if p > F(63,380) else "verify")
    assert d.minimum_cost_plan.kind == "verify"
    assert d.recheck.switched == (d.action_kind == "recover")
    assert s.current_version_id("X") == "X@v1" and not s.observations
    assert s.budgets.verification_remaining == 1 and s.budgets.recovery_remaining == 2


@pytest.mark.parametrize("p,rule,expected", [
    (.15, "reserve", "recover"), (.25, "blind", "verify"),
    (.15, "joint", "verify"), (.25, "joint", "recover")])
def test_ablation(p, rule, expected):
    s, c = toy(p)
    d = RecheckPlanner(c, rule=rule).decide(s)
    assert d.action_kind == expected
    assert d.selected_plan.expected_total == d.expected_total


def test_commit_weight_and_rollback():
    for success in (0., .6, 1.):
        s, c = toy(.25, success=success)
        planner = RecheckPlanner(c)
        planner.states = planner.replays = 0
        pc, checks, check, blind, info = planner._option(s, "X@v1")
        assert pc == pytest.approx(success)
        assert bool(checks) == bool(success)
        # Conditional retry also succeeds only with probability success.
        # On a fail label, the posterior error probability is 0.5.
        assert info == pytest.approx(success * max(0., .18*(8*success-.25)-.25))
        assert blind == pytest.approx(0.)


def test_no_retry_budget_is_exactly_baseline():
    s, c = toy(.25, recovery=1)
    original = RiskJointPlanner(c, method="adaptive", parameter=0.).decide(s)
    d = RecheckPlanner(c).decide(s)
    assert d.recheck.information_gain == 0 and not d.recheck.available
    assert d.selected_plan == original.selected_plan


def test_uninformative_postcheck_has_no_gain():
    s, c = toy(.25, sensitivity=.5, specificity=.5)
    planner = RecheckPlanner(c)
    planner.states = planner.replays = 0
    assert planner._option(s, "X@v1")[2:] == (None, 0., 0.)


def test_bad_rule_rejected():
    _, c = toy(.25)
    with pytest.raises(ValueError):
        RecheckPlanner(c, rule="unknown")
