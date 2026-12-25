"""Incremental ordering, isolation of evidence and exact path identity."""
from itertools import product
from pathlib import Path
from random import Random
from runpy import run_path
import pytest

from dav.budget_manager import BudgetManager
from dav.budget_sim import Watch, evaluate
from dav.certificate_index import ResidualIndex, Winners
from dav.incremental import branch_key, Incremental
from dav.incremental_sim import identical
from dav.interruptible import Interruptible, unresolved
from dav.safe_screening import envelope
from dav.simulator import SyntheticSimulator
from dav.state import DAVState


build = run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))["build"]


@pytest.mark.parametrize("cutoff",[0,16,100])
@pytest.mark.parametrize("n",[1,3,7,12,17,33])
def test_full_prefix_ties(cutoff,n):
    rng = Random(20+n)
    for case in range(20):
        rows = {None:(0.,0.,0.)}
        points = {}
        for j in range(n):
            u = str(j)
            choice = (lambda: rng.randrange(-4,5)*.25) if case%2 else (lambda: rng.random()-.5)
            x,y = choice(),choice()
            rows[u] = x+y,x-abs(choice()),x+abs(choice())
            points[u] = x
        probe = envelope("v",.25,rows)
        tree = ResidualIndex(probe,cutoff=cutoff)
        exact = {None:0.}
        caps = {u:q for u,q in probe.possible.items() if u is not None}
        while caps:
            expected = min((-q,rows[u][1]-rows[u][2],u) for u,q in caps.items())
            assert tree.key==expected
            u = expected[2]
            exact[u] = points[u]
            tree.delete(u,exact[u],rows[u][0]-exact[u])
            caps = unresolved(rows,exact,.25)
        assert tree.key==(float("inf"),)


def test_rounded_cap_is_not_endpoint_order():
    rows = {None:(0.,0.,0.),"P":(2.,0.,0.),"a":(0.,.99,1.),
            "b":(0.,0.,.9999999999999999)}
    tree = ResidualIndex(envelope("v",0.,rows),cutoff=0)
    tree.delete("P",0.,2.)
    assert tree.key[2]=="b"
    assert branch_key(1.,.1,"b") < branch_key(1.,.4,"a")
    assert (1e16-1e16)-1 != 1e16+(-1e16-1)


def test_withdraw_previous_winner():
    w=Winners([(3.,0),(2.,1),(5.,2)])
    w.set(1,(float("inf"),))
    assert w.top==(3.,0)
    w.set(2,(-1.,2))
    assert w.top==(-1.,2)


@pytest.mark.parametrize("variant,limit",list(product(("fast","index","view","reuse"),(0,13,30,80,300))))
@pytest.mark.parametrize("replay",[False,True])
def test_query_and_plan_equivalence(variant,limit,replay):
    before,_,c=build((replay,True,"none",.8,.9))
    s=DAVState(before.graph,BudgetManager(3,4),observations=before.observations,
               recovery_semantics="transactional")
    sim=SyntheticSimulator(c)
    def run(policy):
        w=Watch(policy,False)
        r=sim.run(s,w,seed=19)
        return evaluate("cert",(r,w.history,0.),c,{},limit)
    a=run(Interruptible(c,limit=limit))
    b=run(Incremental(c,variant=variant,limit=limit))
    identical(a,b)
    assert s.observations==before.observations and s.budgets.verification_remaining==3


def test_physical_signature_invalidation():
    from dav.incremental_inference import _physical
    from copy import deepcopy
    s,_,_=build((True,True,"none",.8,.9))
    snap=deepcopy(_physical(s))
    t=s.fork()
    t.record_verification("A@v1","pass")
    assert snap==_physical(t)
    t.graph.versions["A@v1"].repair_success_prob=.321
    assert snap!=_physical(t)
