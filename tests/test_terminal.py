"""Small complete stochastic trees and interrupted-menu regression tests."""
from math import fsum
from pathlib import Path
from runpy import run_path
from copy import deepcopy
import pytest

from dav.budget_manager import BudgetManager
from dav.budget_sim import Watch, evaluate
from dav.exact_belief import ExactBelief
from dav.graph import DependencyGraph
from dav.joint_actions import recover_successors, verify_successors
from dav.joint_planner import JointPlanner
from dav.objective import ObjectiveConfig, TaskTarget
from dav.simulator import SyntheticSimulator
from dav.source_sim import check_prefixes
from dav.state import DAVState
from dav.terminal import Terminal
from dav.terminal_bounds import prior_to_recovery
from dav.terminal_sim import annotate

build = run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))["build"]


def tiny(sen,spe,p):
    g=DependencyGraph()
    for v,prior in (("A",.36),("B",.22)):
        g.add_logical_node(v)
        g.add_version(v,intrinsic_error_prob=prior,verifier_sensitivity=sen,
                      verifier_specificity=spe,repair_success_prob=p,recompute_success_prob=.8,
                      repair_residual_error_prob=.10,repair_cost=1,recompute_cost=1,verify_cost=1)
    g.validate_graph()
    return (DAVState(g,BudgetManager(2,2),recovery_semantics="transactional"),
            ObjectiveConfig(tuple(TaskTarget(v,5,7) for v in ("A","B")),lambda_v=.15,lambda_r=.45))


def follow(s,c,policy):
    d=policy.decide(s)
    v=d.version_id
    if d.action_kind=="stop":
        b=ExactBelief(s.graph,s.observations)
        value=fsum(t.error_loss*b.marginal(s.current_version_id(t.logical_node_id)) for t in c.targets)
    elif d.action_kind=="verify":
        value=c.lambda_v*s.graph.versions[v].verify_cost+fsum(
            prob*follow(child,c,deepcopy(policy))
            for prob,child,_ in verify_successors(s,v,ExactBelief(s.graph,s.observations)))
    else:
        value=fsum(prob*(c.lambda_r*o.recovery_spent+follow(child,c,deepcopy(policy)))
                   for prob,child,o,_ in recover_successors(s,v))
    if not policy.last["forced"]:
        assert policy.last["floor"]-1e-8<=value<=d.expected_total+1e-8
    return value


@pytest.mark.parametrize("parameters",[(.8,.91,.7),(.22,.1,.35),(.5,.5,0.),(1.,1.,1.)])
@pytest.mark.parametrize("limit",[0,4,9,12,40])
def test_complete_tree_bounds(parameters,limit):
    s,c=tiny(*parameters)
    p=Terminal(c,limit=limit)
    value=follow(s,c,p)
    # Both physical costs are one. Depth 2/2 exhausts all feasible actions.
    opt=JointPlanner(c,verification_depth=2,recovery_depth=2,reuse_recovery=False).decide(s)
    assert p.last["floor"]<=opt.expected_total+1e-8
    assert -1e-8<=value-opt.expected_total<=p.last["terminal_gap"]+1e-8


@pytest.mark.parametrize("replay",[False,True])
@pytest.mark.parametrize("strategy",["tables","terminal","share","zero","leaf"])
@pytest.mark.parametrize("extra",[0,1,2,4,6,8,20])
def test_interrupted_objects(replay,strategy,extra):
    before,_,c=build((replay,True,"none",.8,.9))
    s=DAVState(before.graph,BudgetManager(3,4),observations=before.observations,
               recovery_semantics="transactional")
    limit=2*(len(s.graph.logical_nodes)+3)+extra
    w=Watch(Terminal(c,limit=limit,strategy=strategy),False)
    r=SyntheticSimulator(c).run(s,w,seed=20)
    cache={}
    a=evaluate("candidate",(r,w.history,0.),c,cache,limit)
    annotate(a,r,cache,c)
    assert check_prefixes(cache,w.history)==a["calls"]
    assert a["spent"]<=limit
    for t in a["trace"]:
        if t.get("partial"):
            assert t["bounds"]==t.get("marginals",0)+t["strata"]
            assert t["opened"]+t["closed_count"]==t["objects"]
            assert all(v in t["open_ids"] for v,_,_ in t["cells"])
            if t["calls"]:
                assert t["after"]>=t["base"]
    if extra==0 and strategy!="share":
        assert a["trace"][0]["partial"] and not a["trace"][0]["calls"]


def test_two_tests_refute_local_certificate():
    # Posterior .5 after a single positive. Act only on two positives.
    assert .2*.8/(.2*.8+.8*.2)<.6
    assert .16*(.8-.6)-.005*(1+.32)==pytest.approx(.0254)
    assert prior_to_recovery(.2,.12,[(.005,.6)]*2)<=.2-.0254


def test_rollback_is_not_a_fresh_attempt():
    s,c=tiny(.9,.9,.5)
    failed=next(child for _,child,o,_ in recover_successors(s,"A@v1")
                if o.transaction_status=="rolled_back")
    assert failed.budgets.recovery_remaining==1
    assert all(o.transaction_status=="rolled_back"
               for _,_,o,_ in recover_successors(failed,"A@v1"))
    assert any(o.transaction_status=="committed"
               for _,_,o,_ in recover_successors(failed,"B@v1"))
