"""Physical versus virtual budgets, conditional distributions and stop prefixes."""
from pathlib import Path
from runpy import run_path

import pytest
from dav.budget_manager import BudgetManager
from dav.budget_sim import evaluate
from dav.incremental import Incremental
from dav.joint_loss_distribution import JointLossDistribution,LossPair
from dav.recovery_risk import RecoveryRisk
from dav.simulator import SyntheticSimulator
from dav.source_sim import check_prefixes
from dav.state import DAVState
from dav.transfer import Transfer,complement
from dav.transfer_sim import Receipts,compare,check_distributions

build=run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))["build"]


def risk(p):
    dist=JointLossDistribution((LossPair(0.,0.,1.-p),LossPair(20.,0.,p)))
    return RecoveryRisk("a",dist,.8,1.,.25,2)


def test_bayes_table_recovery_and_guard():
    _,_,c=build((False,False,"none",.8,.9))
    r=complement(risk(.35),risk(.8),.25,c)
    assert r.distribution.pairs[-1].probability==pytest.approx(.2)
    assert complement(risk(.35),risk(.8),.8,c) is None
    assert complement(risk(.35),risk(.8),1.,c) is None
    assert complement(risk(.01),risk(.8),.5,c) is None


@pytest.mark.parametrize("mode",["held","dual","spend","resume","both"])
@pytest.mark.parametrize("limit",[0,10,21,40,65,140])
@pytest.mark.parametrize("replay",[False,True])
def test_physical_ledger_and_prefix(mode,limit,replay):
    before,_,c=build((replay,True,"none",.8,.9))
    s=DAVState(before.graph,BudgetManager(3,4),observations=before.observations,
               recovery_semantics="transactional")
    sim=SyntheticSimulator(c)
    def run(policy):
        w=Receipts(policy,False)
        r=sim.run(s,w,seed=21)
        cache={}
        a=evaluate("candidate",(r,w.history,0.),c,cache,limit)
        assert check_prefixes(cache,w.history)==a["calls"]
        assert check_distributions(w.history,w.receipts,c)<1e-9
        return a
    b=run(Incremental(c,limit=limit))
    a=run(Transfer(c,limit=limit,mode=mode))
    tr=a["trace"]
    compare(a,b,mode in ("resume","held"))
    assert sum(t["meter"] for t in tr)==a["spent"]<=limit
    assert sum(t["saved"]-t.get("released",0) for t in tr)==tr[-1]["bank"]
    if mode=="held":
        assert a["spent"]+tr[-1]["bank"]==b["spent"]
        assert a["j"]==b["j"]


def test_no_inheritance_after_physical_change():
    before,_,c=build((False,True,"none",.8,.9))
    p=Transfer(c,limit=200,mode="both")
    p.decide(before)
    child=before.fork()
    child.graph.versions["A@v1"].repair_success_prob=.05
    p.decide(child)
    assert p.last["saved"]==0
