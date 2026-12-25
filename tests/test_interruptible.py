"""Partial exact values, interruption, and the mixed-pair counterexample."""
from itertools import product
from pathlib import Path
from runpy import run_path

import pytest

from dav.budget_manager import BudgetManager
from dav.budget_sim import evaluate, Watch
from dav.interruptible import Interruptible, ORDERS, unresolved
from dav.source_sim import check_prefixes
from dav.exact_belief import ExactBelief
from dav.simulator import SyntheticSimulator
from dav.state import DAVState


build = run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))["build"]


def fixture():
    before, _, c = build((True,True,"none",.8,.9))
    return DAVState(before.graph, BudgetManager(3,4), observations=before.observations,
                    recovery_semantics="transactional"), c


def test_known_unknown_pair_is_essential():
    rows = {None:(0.,0.,0.), "A":(0.,0.,1.), "B":(0.,-1.,0.)}
    known = {None:0., "A":1.}
    assert unresolved(rows,known,.1)["B"] == pytest.approx(1.9)
    # Known A/STOP gains .9. Only B remains, no unknown/unknown pair.
    assert unresolved(rows,dict(known,B=-1.),.1) == {}


def test_same_source_never_counted_twice():
    rows = {None:(0.,0.,0.), "x":(0.,-1.,1.)}
    assert unresolved(rows,{None:0.},.25)["x"] == pytest.approx(.75)


@pytest.mark.parametrize("order,limit",list(product(ORDERS,[0,4,10,17,21,25,36,60,200])))
def test_every_interruption_and_realized_continuation(order, limit, monkeypatch):
    state, c = fixture()
    pol = Interruptible(c,ordering=order,limit=limit,seed=26)
    watch = Watch(pol,False)
    result = SyntheticSimulator(c).run(state,watch,seed=7)
    cache = {}
    row = evaluate(order,(result,watch.history,0.),c,cache,limit)
    assert row["spent"] <= limit
    assert check_prefixes(cache,watch.history) == row["calls"]
    assert all(t["forced"] or t["regret"]<=t["certificate"]+1e-8 for t in row["trace"])
    hits = []
    original = ExactBelief._eliminate_except
    def measured(self, keep):
        hits.append(1)
        return original(self,keep)
    monkeypatch.setattr(ExactBelief,"_eliminate_except",measured)
    p = Interruptible(c,ordering=order,limit=limit,seed=26)
    p.decide(state)
    assert len(hits)==limit-p.remaining
    assert p.last["label"]==p.calls
    if limit==200:
        assert p.last["residual"] < 1e-8


@pytest.mark.parametrize("s,t",list(product((0.,.1,.9,1.),repeat=2)))
def test_rare_impossible_and_inverse_labels(s,t):
    state,c = fixture()
    for v,node in state.graph.versions.items():
        if v not in state.observations:
            node.verifier_sensitivity=s
            node.verifier_specificity=t
    planner = Interruptible(c,limit=200)
    watch = Watch(planner,False)
    sim = SyntheticSimulator(c)
    result = sim.run(state,watch,seed=26)
    cache = {}
    row = evaluate("cert",(result,watch.history,0.),c,cache,200)
    assert check_prefixes(cache,watch.history)==row["calls"]
    assert row["regret"]<1e-8
