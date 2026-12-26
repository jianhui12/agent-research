"""Independent explicit label/transaction trees. No reuse of review columns."""
import numpy as np
import pytest
from dav.budget_manager import BudgetManager
from dav.exact_belief import ExactBelief
from dav.graph import DependencyGraph
from dav.joint_actions import recovery_candidates,recover_successors,verify_successors
from dav.joint_planner import JointPlanner
from dav.objective import ObjectiveConfig,TaskTarget
from dav.pair_moments import Menu
from dav.pair_v0931 import ReviewLaw,vectors,make
from dav.policy import feasible_candidates
from dav.state import DAVState
from test_pair_30 import fork


def last(s,c):
    return JointPlanner(c,verification_depth=0,recovery_depth=1,
                        reuse_recovery=False).decide(s).expected_total


def inspect(s,c,u,commit,mode):
    best=last(s,c)
    if (commit and mode=="back") or (not commit and mode=="fresh"):
        return best
    for v in feasible_candidates(s):
        if commit and v!=s.current_version_id(s.graph.versions[u].node_id):
            continue
        paid=c.lambda_v*s.graph.versions[v].verify_cost
        for p,child,_ in verify_successors(s,v,ExactBelief(s.graph,s.observations)):
            paid+=p*last(child,c)
        best=min(best,paid)
    return best


def tree(s,c,mode):
    stop=JointPlanner(c,verification_depth=0,recovery_depth=0).decide(s).expected_total
    q=[stop]
    for u in recovery_candidates(s):
        q.append(sum(p*(c.lambda_r*o.recovery_spent+inspect(t,c,u,o.transaction_status=="committed",mode))
                     for p,t,o,_ in recover_successors(s,u)))
    for v in feasible_candidates(s):
        q.append(c.lambda_v*s.graph.versions[v].verify_cost+sum(
            p*min(tree(t,c,mode)) for p,t,_ in verify_successors(s,v,ExactBelief(s.graph,s.observations))))
    return q


def get(s,c):
    vs=feasible_candidates(s)
    return Menu(s,ReviewLaw(s,c,vs,recovery_candidates(s)),vs)


@pytest.mark.parametrize("mode",["back","fresh","check"])
def test_intervening_check(mode):
    s,c=fork(1,True,5)
    m=get(s,c)
    old,plain,q=vectors(m,mode)
    assert np.allclose(m.loss-q,tree(s,c,mode),rtol=0,atol=1e-9)
    assert np.all(q+1e-9>=plain) and np.all(plain+1e-9>=old)


def test_reused_label_states_and_budget():
    s,c=fork(2,True,4)
    m=get(s,c)
    q=vectors(m,"check")[2]
    assert np.allclose(m.loss-q,tree(s,c,"check"),rtol=0,atol=1e-9)
    v="A@v1"
    s.record_verification(v,"fail")
    m.law.observe(v,"fail")
    cached=Menu(s,m.law,feasible_candidates(s))
    assert np.allclose(vectors(cached,"check")[2],vectors(get(s,c),"check")[2],rtol=0,atol=1e-9)


def test_new_version_value():
    g=DependencyGraph()
    g.add_logical_node("T")
    g.add_version("T",intrinsic_error_prob=.8,repair_cost=1,verify_cost=1,
                  repair_success_prob=1.,repair_residual_error_prob=.2,
                  verifier_sensitivity=.9,verifier_specificity=.9)
    s=DAVState(g,BudgetManager(1,2),recovery_semantics="transactional")
    c=ObjectiveConfig((TaskTarget("T",1,2),),lambda_v=.05,lambda_r=.05)
    m=get(s,c)
    _,plain,q=vectors(m,"check")
    assert plain.max()==pytest.approx(.55)
    assert q.max()==pytest.approx(.615)
    assert q[-1]==pytest.approx(.50)
    assert np.allclose(m.loss-q,tree(s,c,"check"),atol=1e-10)
    s.record_verification("T@v1","fail")
    _,x,y=vectors(get(s,c),"check")
    assert np.allclose(x,y)


def test_shared_parent_cannot_be_repaired_by_copying():
    g=DependencyGraph()
    for u in "AB":
        g.add_logical_node(u)
        g.add_version(u,intrinsic_error_prob=.5 if u=="A" else 0.,
                      repair_cost=5,verify_cost=1,recompute_cost=1,
                      recompute_success_prob=1.,recompute_intrinsic_error_prob=0.,
                      verifier_sensitivity=.9,verifier_specificity=.9,
                      metadata={"repair_mode":"replay"})
    g.record_execution("ab","compute",["A@v1"],["B@v1"],
        edge_metadata={("A@v1","B@v1"):{"propagation_prob":1.}})
    s=DAVState(g,BudgetManager(1,2),recovery_semantics="transactional")
    c=ObjectiveConfig((TaskTarget("B",1,2),),lambda_v=.05,lambda_r=.05)
    m=get(s,c)
    _,x,y=vectors(m,"check")
    assert np.allclose(m.loss-y,tree(s,c,"check"),atol=1e-10)
    assert np.allclose(x,y) and abs(y.max())<1e-10


def test_debit_and_identical_ve():
    s,c=fork(1,True,6)
    a,b,d=[make(u,c,96) for u in ("both","check","joint")]
    for p in (a,b,d):
        p.decide(s)
    assert a.used==b.used==d.used
    assert d.log[0]["proposed"]==b.log[0]["plan"]
    assert d.log[0]["debit"]<=.01
