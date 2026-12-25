"""Extremal couplings, negative controls and realized accounting."""
from itertools import product
from pathlib import Path
from runpy import run_path
import pytest

from dav.budget_manager import BudgetManager
from dav.identifiability import MODES, conditional, pre_bounds, solve, tail_bounds
from dav.identification_sim import diagnostics, execute
from dav.latent_state import ScenarioNoise
from dav.prefix_inspection import plan
from dav.state import DAVState

base=run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))["build"]


def test_equal_single_snapshot_laws_flip_the_action():
    # Both P(H,old) and P(H,new) stay fixed. Only the residual coupling changes.
    law={0:{0.:.72,20.:.08},1:{0.:.08,20.:.12}}
    strata={0:(.8,.08),1:(.2,.12)}
    low,high=conditional(law,strata,False)
    assert (low,high)==pytest.approx((.8,4.))
    assert conditional(law,strata,True)==pytest.approx((1.6,1.6))
    for i in range(101):
        tau=i/100
        single=[{},{}]
        moment=0.
        early,late=-.25,-.5
        for h,x,y in product((0,1),repeat=3):
            r=.1+.5*h
            w=(.2 if h else .8)*(r if x else 1-r)*(
                tau*(x==y)+(1-tau)*(r if y else 1-r))
            for k,u in enumerate((x,y)):
                single[k][h,u]=single[k].get((h,u),0.)+w
            moment+=w*20*x*y
            early+=w*(.9 if x else .1)*(20*(x-y)-.25)
            late+=w*(.1 if y else .9)*20*(x-y)
        assert low-1e-9<=moment<=high+1e-9
        assert moment==pytest.approx(1.6+2.4*tau)
        for side in single:
            assert side==pytest.approx({(0,0):.72,(0,1):.08,(1,0):.08,(1,1):.12})
        assert early==pytest.approx(1.92*(1-tau)-.315)
        assert late==pytest.approx(1.92*(1-tau)-.5)
        if i in (0,90):
            assert (early>0)==(i==0)


def test_splitting_atoms_and_constant_loss():
    assert tail_bounds({0:.25,3:.5,6:.25},.4)==pytest.approx((.45,1.95))
    assert tail_bounds({1.:1.},.5)==(.5,.5)
    assert tail_bounds({0.:.5,4.:.5},0.)==(0.,0.)
    assert tail_bounds({0.:.5,4.:.5},1.)==(2.,2.)


def test_label_coupling_for_same_and_different_recovery_sources():
    one=("u",1,0,1)
    assert pre_bounds(one,one)==(1,1)
    for d,e in product(range(-2,3),repeat=2):
        for a,b in product(range(-2,3),repeat=2):
            for r,t in product(range(a,3),range(b,3)):
                menu=[(None,0,0,0),("u",d,a,r),("v",e,b,t)]
                pairs=[pre_bounds(x,y) for x,y in product(menu,repeat=2)]
                values=[max(0,x,y)+max(0,d-x,e-y) for x in range(a,r+1) for y in range(b,t+1)]
                assert max(l for l,h in pairs)==min(values)
                assert max(h for l,h in pairs)==max(values)


def fork(replay):
    before,_,c=base((replay,True,"none",.8,.9))
    return DAVState(before.graph,BudgetManager(1,4),observations=before.observations,
                    recovery_semantics="transactional"),c


@pytest.mark.parametrize("replay,s,t",list(product((False,True),(.1,.9),(.1,.9))))
def test_both_directions_and_initial_evidence(replay,s,t):
    state,c=fork(replay)
    for v in state.graph.versions.values():
        v.verifier_sensitivity=s
        v.verifier_specificity=t
    plans={k:solve(state,c,k) for k in MODES}
    report=diagnostics(plans)
    assert report["joint"]["gain"]==pytest.approx(plan(state,c)["plans"]["free"]["gain"])
    assert report["strata"]["uncovered"]==0
    assert report["separator"]["point_error"]<1e-8
    if abs(s+t-1)<1e-10:
        assert report["box"]["width"]==pytest.approx(0.)
    assert state.budgets.verification_remaining==1 and state.budgets.recovery_remaining==4


def test_later_failure_does_not_erase_an_earlier_label_or_charge_a_rejected_suffix():
    state,c=fork(False)
    truth={v:False for v in state.graph.versions}
    class EarlyPass(ScenarioNoise):
        def uniform(self,*key):
            if key[0]=="verification":
                return .99
            if key[0]=="operation-success":
                return 0. if key[-1]=="A@v1" else .99
            return .99
    noise=EarlyPass(1)
    trial=("probe","A@v1","A@v2","fail",1)
    end,hidden,info=execute(state,c,trial,truth,noise)
    assert info["checked"] and info["reject"] and not info["rollback"]
    assert hidden==truth and end.current_version_id("A")=="A@v1"
    assert end.budgets.verification_remaining==0 and end.budgets.recovery_remaining==3
    end,hidden,info=execute(state,c,("probe","A@v1","A@v2","pass",1),truth,noise)
    assert info["checked"] and info["rollback"] and not info["reject"]
    assert hidden==truth and end.budgets.recovery_remaining==0
    assert state.budgets.recovery_remaining==4


def test_new_candidate_only_inspected_if_reached():
    state,c=fork(False)
    truth={v:False for v in state.graph.versions}
    class Fail(ScenarioNoise):
        def uniform(self,*key):
            return .9999
    end,hidden,info=execute(state,c,("probe","A@v1","A@v2","pass",1),truth,Fail(1))
    assert info["rollback"] and not info["checked"] and hidden==truth
    assert end.budgets.verification_remaining==1 and end.budgets.recovery_remaining==3
