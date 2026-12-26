import pytest
from dav.pair_v0932 import Corrected, reserve, EPS
from dav.source_audit32 import compare
from dav.scenarios import ScenarioConfig,make_scenario


def history(p=.75,a=.9):
    cfg=ScenarioConfig(recovery_mode="derived",recovery_semantics="transactional",
          propagation=p,sensitivity=a,specificity=a,verification_budget=5,recovery_budget=10)
    s,c=make_scenario("fanout",cfg,graph_seed=0)
    for i in (4,5,6):
        s.record_verification("D%d@v1"%i,"fail" if i==6 else "pass")
    return s,c


@pytest.mark.parametrize("p,a",[(.75,.9),(.5,.7)])
def test_bound_contains_full_value(p,a):
    s,c=history(p,a)
    exact=compare(s,c,"D3@v1","D6@v1")
    assert exact["switch"]
    orig=s.budgets.recovery_remaining
    pc=Corrected(c,224,"cert")
    pc.decide(s)
    t=pc.log[0]
    gl,gu,fl,fu=t["bounds"]
    g,f,_=exact["full"]
    assert gl-EPS<=g<=gu+EPS and fl-EPS<=f<=fu+EPS
    if g>0:
        assert not t["retain"]
    if t["retain"]:
        assert g<0 and f>0
    assert pc.used+reserve(s)<=224
    assert s.budgets.recovery_remaining==orig
    assert t["extra"]==pc.used-8
    step=Corrected(c,224,"step")
    step.decide(s)
    assert step.log[0]["backup"]==pytest.approx(exact["backup"],abs=1e-8)


@pytest.mark.parametrize("mode",["step","cert"])
def test_out_of_credit(mode):
    s,c=history()
    policy=Corrected(c,8+reserve(s),mode)
    d=policy.decide(s)
    assert policy.log[0]["abstain"] and policy.used==8
    assert d.version_id=="D6@v1"


def test_once_and_law_reuse():
    s,c=history()
    from dav.pair_v0932 import make
    pc=make("keep",c,224)
    assert pc.decide(s).version_id=="D3@v1"
    # A repeated state is used to isolate the once-only policy flag.
    assert pc.decide(s).version_id=="D6@v1"
    assert pc.log[0]["retain"] and "conflict" not in pc.log[1]
