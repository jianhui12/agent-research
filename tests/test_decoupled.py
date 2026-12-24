"""用独立的枚举条件核对各组允许的首动作与风险约束。"""
from itertools import permutations

import pytest

from dav.experiment_policies import DECOUPLED_SCOPES
from dav.risk_joint_planner import RiskJointPlanner, RiskPlan, _choose_plan
from dav.scenarios import ScenarioConfig, make_scenario

STOP = RiskPlan("stop", None, 10., 0.)


@pytest.mark.parametrize("kind", ["recover", "verify"])
@pytest.mark.parametrize("scope", list(DECOUPLED_SCOPES.values()) + ["full"])
def test_restrict_before_pruning(kind, scope):
    best = RiskPlan(kind, "a", 8., 3.)
    safe = RiskPlan(kind, "b", 8.2, .4)
    # 另一个动作类型的候选支配 b。先算全局前沿会错误删除 b。
    cross = RiskPlan("verify" if kind == "recover" else "recover", "c", 8.1, .1)
    expensive = RiskPlan(kind, "d", 8.201, 0.)
    if scope == "full" or (kind == "recover" and scope in ("defer", "within_defer")):
        want = cross
    elif (scope == "within_kind" or scope == kind+"_only"
          or (scope == "within_defer" and kind == "verify")):
        want = safe
    else:
        want = best
    for plans in permutations([cross, expensive, safe, best]):
        chosen, minimum, limit, frontier = _choose_plan(plans, STOP, "adaptive", .1, scope=scope)
        assert (minimum, limit, chosen) == (best, 8.2, want)
        assert chosen in frontier
        assert _choose_plan(plans, STOP, "adaptive", 0., scope=scope)[0] == best


@pytest.mark.parametrize("scope", list(DECOUPLED_SCOPES.values()))
def test_no_gain_must_stop_and_protected_plan_is_unchanged(scope):
    assert _choose_plan([RiskPlan("verify", "x", 10., 0.)], STOP,
                        "adaptive", .1, scope=scope)[0] == STOP
    state, cfg = make_scenario("fanout", ScenarioConfig(recovery_semantics="transactional",
                              verification_budget=5, recovery_budget=10, recovery_mode="derived"))
    d = RiskJointPlanner(cfg, method="adaptive", parameter=.1, scope=scope).decide(state)
    assert d.scope == scope and d.expected_total <= d.cost_limit + 1e-12
    if scope in ("recover_only", "defer") and d.minimum_cost_plan.kind == "verify":
        assert d.selected_plan == d.minimum_cost_plan


@pytest.mark.parametrize("method,scope", [("eta","verify_only"), ("epsilon","defer"),
                                          ("adaptive","typo")])
def test_scope_validation(method, scope):
    _, cfg = make_scenario("diamond", ScenarioConfig())
    with pytest.raises(ValueError, match="Scope"):
        RiskJointPlanner(cfg, method=method, parameter=.1, scope=scope)
