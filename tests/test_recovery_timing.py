"""核对信息价值分解、分支可行性和时机规则的干预范围。"""
import pytest

from dav.exact_belief import ExactBelief
from dav.joint_actions import recovery_candidates, verify_successors
from dav.joint_planner import JointPlanner
from dav.policy import feasible_candidates
from dav.recovery_risk import estimate_recovery_risk
from dav.recovery_timing import TimingPlanner, accept, information_value
from dav.risk_joint_planner import RiskPlan, RiskJointPlanner
from dav.scenarios import make_scenario, ScenarioConfig


def setup_case(budget=5):
    return make_scenario("fanout", ScenarioConfig(
        recovery_semantics="transactional", recovery_mode="derived",
        verification_budget=budget, recovery_budget=10))


@pytest.mark.parametrize("net,left,answer", [
    (1,1,(True,True,True)), (1,0,(True,False,False)),
    (0,1,(False,True,False)), (-1,0,(False,False,False))])
def test_switches(net,left,answer):
    assert tuple(accept(k,net,left) for k in ("value","reserve","both")) == answer
    with pytest.raises(ValueError):
        accept("invalid",net,left)


def test_best_observation_and_proposed_continuation_differ():
    stop = RiskPlan("stop",None,12,0)
    direct = RiskPlan("recover","d",8,2)
    proposed = RiskPlan("verify","v",10.2,.1)
    cheaper = RiskPlan("verify","v",8.5,.5)
    other = RiskPlan("verify","w",7,.1)
    result = information_value([direct,proposed,cheaper,other],stop,proposed,.5)
    assert result == pytest.approx((10,1.5,1.3,-.3))
    costly = RiskPlan("verify","v",11,0)
    assert information_value([direct,costly],stop,costly,.5) == pytest.approx((10,0,.5,-1))


@pytest.mark.parametrize("scope", ["full","defer"])
@pytest.mark.parametrize("budget,rule,want", [(1,"reserve","recover"),(5,"both","verify"),
                                               (1,"value","verify")])
def test_override_and_rejection_coherence(scope,budget,rule,want):
    state,cfg = setup_case(budget)
    planner = TimingPlanner(cfg,scope=scope,rule=rule)
    planner.states = planner.replays = 0
    stop = RiskPlan("stop",None,20,0)
    direct = RiskPlan("recover","D1@v1",8,2)
    v = min(feasible_candidates(state),key=lambda u:state.graph.versions[u].verify_cost)
    check = RiskPlan("verify",v,8.25,.1,(("pass",None),("fail","D1@v1")))
    d = planner._decide_from_plans(state,[direct,check],stop)
    assert d.action_kind == d.reason == d.selected_plan.kind == want
    assert d.version_id == d.selected_plan.version_id
    assert d.expected_total == d.selected_plan.expected_total <= d.cost_limit
    assert d.selected_plan in d.frontier
    assert d.timing.fallback == direct and d.timing.proposed == check
    assert state.budgets.verification_remaining == budget and not state.observations
    for _,child,_ in verify_successors(state,v,ExactBelief(state.graph,state.observations)):
        assert len(feasible_candidates(child)) == d.timing.next_checks
        assert tuple(recovery_candidates(child)) == d.timing.recovery_sources


def test_exhaustive_information_against_independent_posterior_replay():
    s,c = setup_case()
    def optimum(st):
        immediate = JointPlanner(c,verification_depth=0,recovery_depth=0).decide(st).baseline_cost
        for u in recovery_candidates(st):
            est = estimate_recovery_risk(st,u,c)
            immediate = min(immediate, est.expected_total+est.distribution.expected_degradation)
        return immediate
    class Capture(RiskJointPlanner):
        def _decide_from_plans(self,state,plans,stop):
            return plans,stop
    plans,stop = Capture(c,method="adaptive",parameter=.1).decide(s)
    proposal = next(p for p in plans if p.kind=="verify")
    v = proposal.version_id
    gross = optimum(s)-sum(prob*optimum(child) for prob,child,_ in
                            verify_successors(s,v,ExactBelief(s.graph,s.observations)))
    fee = c.lambda_v*s.graph.versions[v].verify_cost
    _,value,gap,net = information_value(plans,stop,proposal,fee)
    assert value == pytest.approx(gross)
    assert gap >= -1e-10 and net == pytest.approx(value-gap-fee)


def test_no_change_without_deferral():
    state,cfg = setup_case(0)
    assert TimingPlanner(cfg,scope="full",rule="value").decide(state) == (
        RiskJointPlanner(cfg,method="adaptive",parameter=.1).decide(state))
    with pytest.raises(ValueError):
        TimingPlanner(cfg,scope="verify_only",rule="value")
