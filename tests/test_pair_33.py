"""Counterexamples, prefix-bound containment, and differential accounting."""
from types import SimpleNamespace
import pytest
from dav.pair_v0932 import reserve,EPS
from dav.pair_v0933 import Guided,make,priority,select
from dav.source_audit32 import compare
from test_pair_32 import history


def test_probability_and_price_counterexamples():
    old=priority(.04,15,20,.3,.01,1)
    new=priority(.1,2,20,.3,.01,1)
    assert old>new and old/4<new
    assert 1+.04*.25<1.3 and .01<.03
    assert 1.60>1.30+.1*2
    assert priority(.06,10,20,.24,.01,1)>priority(.04,10,20,.24,.01,1)
    assert 1.26+.06*.25<1.50<1.26+.04*10


def test_score_ignores_completed_criterion():
    assert priority(.1,4,20,-1,-1,1)==0
    assert priority(.1,4,20,-1,.1,1)==pytest.approx(.01)
    assert priority(.1,4,20,.1,-1,1)==pytest.approx(.005,abs=1e-8)
    a=SimpleNamespace(low=20.,work=[(-.04,1,None,15,4)])
    b=SimpleNamespace(low=20.,work=[(-.10,1,None,2,1)])
    assert select([a,b],"rate",.3,.01)==(1,0)
    assert select([a,b],"cap",.3,.01)==(1,0)


@pytest.mark.parametrize("mode",["cap","gain","rate"])
def test_budget_and_fallback(mode):
    s,c=history()
    m=Guided(c,8+reserve(s),mode)
    a=m.decide(s)
    assert a.version_id=="D6@v1" and m.used==8
    assert m.log[0]["abstain"] and not m.log[0]["retain"]


@pytest.mark.parametrize("p,a",[(.75,.90),(.50,.70)])
def test_all_prefixes_and_old_solver(p,a):
    s,c=history(p,a)
    exact=compare(s,c,"D3@v1","D6@v1")
    original=make("cert",c,224)
    original.decide(s)
    for mode in ("replay","cap","gain","rate"):
        trace=[]
        def observe(x,y):
            for bounds,key in ((x,"old"),(y,"new")):
                l,u,f,h=bounds
                j,v,_=exact[key]["full"]
                assert l-EPS<=j<=u+EPS and f-EPS<=v<=h+EPS
            trace.append((x,y))
        m=Guided(c,224,mode,observe)
        m.decide(s)
        d=m.log[0]
        assert len(trace)==d["expanded"]+1 and m.used+reserve(s)<=224
        if mode=="replay":
            assert all(d[k]==original.log[0][k] for k in ("bounds","extra","retain","abstain"))
        else:
            for before,after in zip(trace,trace[1:]):
                for x,y in zip(before,after):
                    assert x[0]<=y[0]+EPS and x[1]+EPS>=y[1]
                    assert x[2]<=y[2]+EPS and x[3]+EPS>=y[3]
        if d["retain"]:
            assert exact["full"][0]<0 and exact["full"][1]>0
