"""Independent transaction enumeration and exact label-tree differentials."""
import numpy as np
import pytest
from dav.budget_manager import BudgetManager
from dav.exact_belief import ExactBelief
from dav.graph import DependencyGraph
from dav.joint_actions import recovery_candidates, recover_successors, verify_successors
from dav.joint_planner import JointPlanner
from dav.objective import ObjectiveConfig,TaskTarget
from dav.pair_moments import Menu
from dav.pair_v0930 import ContinuationLaw, actions, decide, make, scopes
from dav.policy import feasible_candidates
from dav.scenarios import ScenarioConfig,make_scenario
from dav.state import DAVState


def sample(g,targets,budget,checks=0):
    g.validate_graph()
    s=DAVState(g,BudgetManager(checks,budget),recovery_semantics="transactional")
    c=ObjectiveConfig(tuple(TaskTarget(v,1,2) for v in targets),lambda_v=.01,lambda_r=.1)
    return s,c


def independent(a):
    g=DependencyGraph()
    for v,cost,p in zip("ABC",[a,1,1],[.8,.55,.5]):
        g.add_logical_node(v)
        g.add_version(v,intrinsic_error_prob=p,repair_residual_error_prob=0.,
                      repair_success_prob=1.,repair_cost=cost)
    return sample(g,"ABC",2)


def fork(checks=0,noisy=False,budget=4):
    g=DependencyGraph()
    for v in "UAB":
        g.add_logical_node(v)
        g.add_version(v,intrinsic_error_prob=.42 if noisy else 1.,
            repair_success_prob=.92 if noisy else 1.,recompute_success_prob=.5,
            repair_cost=1,recompute_cost=1,verify_cost=1,
            verifier_sensitivity=.89,verifier_specificity=.91,
            repair_residual_error_prob=.03,recompute_intrinsic_error_prob=.12 if noisy else 0.,
            metadata={"repair_mode":"replay"} if v!="U" else {})
        if v!="U":
            edge=("U@v1",v+"@v1")
            g.record_execution("make"+v,"compute",[edge[0]],[edge[1]],
                edge_metadata={edge:{"propagation_prob":.75 if noisy else 0.}})
    return sample(g,"AB",budget,checks)


def menu(s,c):
    vs=feasible_candidates(s)
    return Menu(s,ContinuationLaw(s,c,vs,recovery_candidates(s)),vs)


def exhaustive(s,c):
    # Only the prefix may verify. Below the first transaction use actual
    # child graphs, evidence and balances, never the shared moment identities.
    r=JointPlanner(c,verification_depth=0,recovery_depth=2,reuse_recovery=False).decide(s)
    costs={("stop",None):r.baseline_cost}
    costs.update({(x.action.kind,x.action.version_id):x.expected_total for x in r.ranking})
    belief=ExactBelief(s.graph,s.observations)
    for v in feasible_candidates(s):
        fee=c.lambda_v*s.graph.versions[v].verify_cost
        costs["verify",v]=fee+sum(p*min(exhaustive(child,c).values())
                                   for p,child,_ in verify_successors(s,v,belief))
    return costs


def compare(s,c):
    m=menu(s,c)
    _,q=actions(m,"both")
    ref=exhaustive(s,c)
    order=[("stop",None)]+[("recover",v) for v in m.law.sources[1:]]+[("verify",v) for v in m.vs]
    assert np.allclose(m.loss-q,[ref[k] for k in order],atol=1e-9,rtol=0)


@pytest.mark.parametrize("a,r1,r2,gap",[(2,.60,.85,.25),(1,.70,1.15,0.)])
def test_value_is_not_regret(a,r1,r2,gap):
    s,c=independent(a)
    m=menu(s,c)
    assert decide(m,"both")[0]==pytest.approx(r2)
    assert m.meta["base"]==pytest.approx(r1)
    assert m.meta["regret"]==pytest.approx(gap)
    compare(s,c)


def test_equal_balances_different_events():
    s,c=fork()
    m=menu(s,c)
    i=m.law.sources.index("U@v1")
    r1,r2=actions(m,"both")
    assert r1[i]==pytest.approx(.20)
    assert r2[i]==pytest.approx(.65)
    assert actions(m,"commit")[1][i]==pytest.approx(.20)
    assert actions(m,"rollback")[1][i]==pytest.approx(.65)
    compare(s,c)
    vals=[]
    for p,t,e,_ in recover_successors(s,"U@v1"):
        if e.transaction_status=="rolled_back":
            assert t.budgets.recovery_remaining==1
            vals.append(max(actions(menu(t,c),"both")[1]))
            compare(t,c)
    assert sorted(vals)==pytest.approx([0.,.9,.9])


@pytest.mark.parametrize("checks,budget",[(0,2),(0,5),(1,4),(2,4)])
def test_all_first_actions(checks,budget):
    s,c=fork(checks,True,budget)
    compare(s,c)


def test_recondition_after_commit_and_verification():
    s,c=fork(1,True,6)
    s.record_verification("A@v1","fail")
    t=next(t for _,t,o,_ in recover_successors(s,"A@v1") if o.transaction_status=="committed")
    compare(t,c)


def test_cached_ve_and_unmodified_old_policy():
    s,c=fork(2,True,5)
    p=make("both",c,96)
    q=make("all",c,96)
    p.decide(s)
    q.decide(s)
    assert p.used==q.used
    assert p.log[0]["base"]==pytest.approx(q.log[0]["gain"])
    v="A@v1"
    s.record_verification(v,"fail")
    p.previous=v
    p.decide(s)
    assert p.log[-1]["spent"]==0
    assert p.log[-1]["gain"]==pytest.approx(decide(menu(s,c),"both")[0])


def test_reject_overlaps_and_nonreplay():
    s,_=make_scenario("fanout",ScenarioConfig(recovery_semantics="transactional"))
    with pytest.raises(ValueError,match="replay"):
        scopes(s,recovery_candidates(s))
    g=DependencyGraph()
    for v in "ABC":
        g.add_logical_node(v)
        g.add_version(v,metadata={"repair_mode":"replay"})
    g.record_execution("join","compute",["A@v1","B@v1"],["C@v1"])
    s,_=sample(g,"C",6)
    with pytest.raises(ValueError,match="non-laminar"):
        scopes(s,recovery_candidates(s))
