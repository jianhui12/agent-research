"""Enumerate both hidden labels and physical outcomes on small forks."""
from itertools import product
from pathlib import Path
from random import Random
from runpy import run_path

import numpy as np
import pytest

from dav.exact_belief import ExactBelief
from dav.joint_actions import recover_successors, recovery_candidates
from dav.policy import feasible_candidates
from dav.prefix_inspection import plan, insert, support, Point
from dav.state import DAVState
from dav.budget_manager import BudgetManager

base=run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))["build"]


def brute(s, c):
    results={a:0. for a in ("direct","before","full","source","birth","free")}
    pre={v:[0.,0.] for v in feasible_candidates(s)}
    for u in recovery_candidates(s):
        paths=list(recover_successors(s,u))
        win=[(p,t,o) for p,t,o,_ in paths if o.transaction_status=="committed"]
        if not win:
            continue
        (p,t,o),=win
        b=ExactBelief(t.graph,t.observations)
        axes,joint=b.joint_probabilities(list(t.graph.versions))
        m=len(o.events)
        vs=[(v,0) for v in pre]+[(e.new_version_id,i+1) for i,e in enumerate(o.events)]
        cost=sum(z*r.recovery_spent*c.lambda_r for z,_,r,_ in paths)
        delta={}
        for bits,prob in np.ndenumerate(joint):
            status=dict(zip(axes,bits))
            def loss(state):
                return sum(k.error_loss*status[state.current_version_id(k.logical_node_id)] for k in c.targets)
            delta[bits]=loss(s)-loss(t)
        results["direct"]=max(results["direct"],p*sum(float(joint[x])*d for x,d in delta.items())-cost)
        for v,birth in vs:
            art=t.graph.versions[v]
            h=art.verify_cost*c.lambda_v
            for label in (0,1):
                prob=gain=0.
                for bits,d in delta.items():
                    f=art.verifier_sensitivity if bits[axes.index(v)] else 1-art.verifier_specificity
                    mass=float(joint[bits])*(f if label else 1-f)
                    prob+=mass
                    gain+=mass*d
                if not birth:
                    pre[v][label]=max(pre[v][label],p*gain-cost*prob)
                for i in range(max(1,birth),m+1):
                    score=0.
                    for z,_,r,_ in paths:
                        prefix=r.events[:i]
                        if len(prefix)<i or any(e.outcome!="succeeded" for e in prefix):
                            score-=z*c.lambda_r*r.recovery_spent
                            continue
                        score-=z*h
                        score-=z*c.lambda_r*(prob*r.recovery_spent+(1-prob)*sum(e.cost for e in prefix))
                        if r.transaction_status=="committed":
                            score+=z*gain
                    for k,ok in (("full",i==m),("birth",i==birth),("source",i==1),("free",True)):
                        if ok:
                            results[k]=max(results[k],score)
    for v,values in pre.items():
        results["before"]=max(results["before"],sum(values)-s.graph.versions[v].verify_cost*c.lambda_v)
    for a in ("before","full"):
        results[a]=max(results["direct"], results[a])
    results["ends"]=max(results["before"],results["full"])
    for a in ("source","birth","free"):
        results[a]=max(results["ends"],results[a])
    return results


@pytest.mark.parametrize("replay,old_fail,pc,rho",list(product((False,True),(False,True),(.8,.97),(.55,.9))))
def test_paths_vs_affine(replay,old_fail,pc,rho):
    before,_,c=base((replay,old_fail,"none",pc,rho))
    s=DAVState(before.graph, BudgetManager(1,4), observations=before.observations,
               recovery_semantics="transactional")
    expected=brute(s,c)
    actual=plan(s,c)["plans"]
    assert max(abs(expected[k]-actual[k]["gain"]) for k in expected)<1e-8
    assert s.budgets.recovery_remaining==4 and s.budgets.verification_remaining==1


def test_suffix_queries_and_equal_slopes():
    rng=Random(123)
    for _ in range(50):
        pts=[]
        hull=[]
        a=b=0.
        for i in reversed(range(25)):
            a+=rng.choice((0.,rng.random()/25))
            b+=rng.choice((0.,rng.random()))
            pts.append(Point(i,a,b))
            insert(hull,pts[-1])
            for r,h in [(1.,0.),(0.,1.),(rng.random(),rng.random()*5)]:
                def f(t):
                    return t.saved*r-t.reach*h
                assert abs(f(support(hull,r,h))-max(map(f,pts)))<1e-9


def test_no_recovery_or_no_checks():
    before,_,c=base((False,True,"none",.8,.9))
    for v,r in ((0,4),(1,0)):
        s=DAVState(before.graph, BudgetManager(v,r), observations=before.observations,
                   recovery_semantics="transactional")
        values=plan(s,c)["plans"]
        assert all(abs(x["gain"]-values["direct"]["gain"])<1e-8 for x in values.values())


def test_waiting_strictly_beats_both_birth_and_finish():
    # A three-stage chain. The middle operation may fail before a check is paid.
    pts=[Point(1,1.,.375),Point(2,.5,.125),Point(3,.5,0.)]
    hull=[]
    for t in reversed(pts):
        insert(hull,t)
    assert support(hull,.34,.25).stage==2
    assert [-.625+.5*7.32+.34*t.saved-.25*t.reach for t in pts] == pytest.approx(
        [2.9125,2.9525,2.9100])


@pytest.mark.parametrize("alpha", [0., .95, 1.])
def test_identical_marginals_different_optimal_decisions(alpha):
    from dav.graph import DependencyGraph
    from dav.objective import ObjectiveConfig, TaskTarget
    g=DependencyGraph()
    for node in ("H","X"):
        g.add_logical_node(node)
    g.add_version("H",intrinsic_error_prob=.2,verify_cost=2,repair_cost=2)
    eps=.2*(1-alpha)
    g.add_version("X",intrinsic_error_prob=eps,verifier_sensitivity=.9,
                  verifier_specificity=.9,verify_cost=1,recompute_cost=1,
                  recompute_success_prob=1.,metadata={"repair_mode":"replay"})
    link=("H@v1","X@v1")
    g.record_execution("initial","compute",[link[0]],[link[1]],
                       edge_metadata={link:{"propagation_prob":alpha/(1-eps)}})
    g.validate_graph()
    s=DAVState(g,BudgetManager(1,1),recovery_semantics="transactional")
    c=ObjectiveConfig((TaskTarget("X",20,30),),lambda_r=.25,lambda_v=.25)
    after=next(t for _,t,o,_ in recover_successors(s,"X@v1")
               if o.transaction_status=="committed")
    posterior=ExactBelief(after.graph,after.observations)
    assert posterior.marginal("X@v1")==pytest.approx(.2)
    assert posterior.marginal("X@v2")==pytest.approx(.2)
    _,joint=posterior.joint_probabilities(("X@v1","X@v2"))
    assert joint[1,1]==pytest.approx(.04+.16*alpha**2)
    plans=plan(s,c)["plans"]
    gross=2.56*(1-alpha**2)
    assert plans["full"]["gain"]==pytest.approx(max(0.,gross-.50))
    assert plans["free"]["gain"]==pytest.approx(max(0.,gross-.315))
    assert plans["free"]["choice"][0]==("before" if alpha==0 else "stop")
    if alpha==.95:
        assert plans["decorrelated"]["choice"][0]=="probe"
        assert plans["decorrelated"]["gain"]==pytest.approx(-.2504)
