import numpy as np
import pytest
from dav.scenarios import make_scenario,ScenarioConfig
from dav.joint_actions import recover_successors
from dav.pair_v0937 import (Switch,gate,Menu,MaskLaw,feasible_candidates,recovery_candidates,
                          prior,base,Kernels,TransportLaw,alternative,stable)

def history(labels=("fail","fail")):
    s,c=make_scenario("fanout",ScenarioConfig(recovery_mode="derived",recovery_semantics="transactional",
                                            verification_budget=5,recovery_budget=10))
    for u,y in zip(("D4","D6"),labels):
        s.record_verification(u+"@v1",y)
    return s,c

@pytest.mark.parametrize("mode,expect",[("limited",True),("open",True),("guard",False),("priced",True)])
def test_gates(mode,expect):
    _,c=history()
    assert gate(mode,c,-1.29,.066,-.0095,.65)==expect
    assert not gate(mode,c,-1.,.01,.0001,0.)
    assert not gate(mode,c,-1.,0.,-.01,0.)
    assert not gate(mode,c,.01,.02,-.01,0.)

def test_risk_price():
    _,c=history()
    assert not gate("priced",c,-.1,.02,0.,.5)
    assert not gate("priced",c,-2.,.02,0.,1.01)
    assert gate("guard",c,-.1,.02,0.,0.)

@pytest.mark.parametrize("mode,expected",[("local","recover"),("freeze","verify"),("priced","verify")])
def test_no_search_credit(mode,expected):
    s,c=history()
    p=Switch(c,8+base.reserve(s),mode)
    a=p.decide(s)
    assert a.version_id=="D0@v1" and a.action_kind==expected
    assert p.used==8 and p.log[0]["timing"]
    if mode=="priced": assert p.log[0]["interrupted"]

def test_transfer_rollback_and_commit():
    s,c=history()
    vs=feasible_candidates(s)
    parent=MaskLaw(s,c,vs,recovery_candidates(s))
    kernels=Kernels()
    rows=list(recover_successors(s,"D2@v1"))
    assert {e.transaction_status for _,_,e,_ in rows}=={"committed","rolled_back"}
    for _,t,e,_ in rows:
        src=recovery_candidates(t)
        vs=feasible_candidates(t)
        l=TransportLaw(t,c,vs,src,parent,kernels)
        r=MaskLaw(t,c,vs,src)
        assert l.axes==r.axes
        np.testing.assert_allclose(l.mass,r.mass,atol=1e-10)
        np.testing.assert_allclose(l.mass@l.g,r.mass@r.g,atol=1e-10)
        for x,y in zip(prior.vectors(Menu(t,l,vs),"check"),prior.vectors(Menu(t,r,vs),"check")):
            np.testing.assert_allclose(x,y,atol=1e-9)
    assert kernels.hits>0

def test_post_label_transport():
    s,c=history(())
    law=MaskLaw(s,c,feasible_candidates(s),recovery_candidates(s))
    s.record_verification("D4@v1","fail")
    law.observe("D4@v1","fail")
    _,child,_,_=next(recover_successors(s,"D0@v1"))
    vs=feasible_candidates(child)
    src=recovery_candidates(child)
    l=TransportLaw(child,c,vs,src,law,Kernels())
    r=MaskLaw(child,c,vs,src)
    np.testing.assert_allclose(l.mass,r.mass,atol=1e-10)

def test_reverse_conflict():
    s,c=history(())
    for u,y in zip(("D4","D5","D6"),("pass","fail","pass")):
        s.record_verification(u+"@v1",y)
    p=Switch(c,224,"local")
    a=p.decide(s)
    assert p.log[0]["verify_now"] and a.version_id=="D2@v1"

def test_zero_unobservable_change():
    s,c=history(())
    p=Switch(c,224,"priced")
    p.decide(s)
    assert not p.fired and len(p.log)==1

def test_benchmark_dispatch():
    from dav.pair_v0937 import ARMS,MODES,make
    s,c=history()
    assert [u for u,cls in ARMS.items() if cls is None]==["fast"]
    for u in MODES:
        assert isinstance(make(u,c,224),ARMS[u])
