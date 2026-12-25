import math

import pytest

from dav.joint_actions import recover_successors
from dav.recovery_risk import _operation_template
from dav.risk_joint_planner import RiskPlan
from dav.rollback_guard import GuardedDynamic, GuardedPair, GuardedParent, rollback_waste
from dav.scenarios import ScenarioConfig, make_scenario


def graph(budget=10, repair=.9, replay=.95):
    return make_scenario("fanout", ScenarioConfig(
        recovery_semantics="transactional", recovery_mode="derived",
        recovery_budget=budget, repair_success=repair, recompute_success=replay))


@pytest.mark.parametrize("budget,repair,replay", [(10,1.,1.), (10,0.,1.), (10,.9,.95),
                                                 (2,1.,1.), (10,1.,0.)])
def test_expected_waste_equals_independent_path_sum(budget, repair, replay):
    s,_ = graph(budget, repair, replay)
    op = _operation_template(s, "D0@v1", 4096)
    exact = math.fsum(p*o.recovery_spent for p,_,o,_ in recover_successors(s, "D0@v1")
                      if o.transaction_status == "rolled_back")
    assert rollback_waste(s, op) == pytest.approx(exact)


@pytest.mark.parametrize("cls", [GuardedDynamic, GuardedPair, GuardedParent])
def test_gate_retains_original_positive_verification_and_score(cls, monkeypatch):
    s,c = graph()
    p = cls(c)
    p.states = p.replays = 0
    stop = RiskPlan("stop", None, 12., 0.)
    r = RiskPlan("recover", "D0@v1", 8., 0.)
    v = RiskPlan("verify", "D4@v1", 7.99, 0.)
    monkeypatch.setattr("dav.joint_recheck.last_check", lambda *a: True)
    opt, details = p._evaluate(s, r, [r,v])
    assert details["downstream"] == 6 and details["rollback_waste"] > 1
    assert len(details["sources"]) <= 2
    # Isolate veto from the strength of the continuation estimate.
    monkeypatch.setattr(p, "_evaluate", lambda *args: ((opt[0], opt[1], opt[2], 0., 1.), details))
    d = p._decide_from_plans(s, [v,r], stop)
    assert d.recheck.veto and d.recheck.proposed and not d.recheck.switched
    assert d.selected_plan == v and d.expected_total==7.99
    assert d.recheck.adjusted_q==7.


def test_boundary_and_small_scope_do_not_veto():
    _,c = graph()
    p = GuardedDynamic(c)
    for count,waste in ((1,3.), (6,1.), (2,1.+1e-14)):
        actual,details = p._gate(True, dict(waste_limit=1., downstream=count,
                                            rollback_waste=waste))
        assert actual and not details["veto"]
    actual,details = p._gate(False, dict(waste_limit=1., downstream=6, rollback_waste=4.))
    assert not actual and not details["veto"]
