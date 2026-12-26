import pytest
from dav.pair_v0934 import Adaptive,forest,EPS,make,width_choice
from dav.pair_v0932 import reserve
from dav.depth_cases34 import example,PARAMETERS,differential
from dav.source_audit32 import compare
from test_pair_32 import history


def test_nested_and_disjoint():
    # A parent excludes its descendants. Raw and priced envelopes can prefer different sets.
    assert forest({frozenset("AB"):(7.,2.),frozenset("A"):(4.,2.),
                   frozenset("B"):(2.,1.),frozenset("Z"):(1.,-.2)})==(8.,3.)
    assert forest({})==(0,0)


@pytest.mark.parametrize("p",PARAMETERS)
def test_strict_one_step_and_conflicting_risk(p):
    ref=differential(p)
    s,c=example(p)
    m=make("step",c,96)
    assert m.decide(s).version_id=="C@v1"
    assert abs(m.log[0]["backup"]-ref["backup"])<EPS
    assert (ref["full"][0]<0)==(p in (5,10,25,30,32,35))
    check(s,c,ref,"early",96)


def check(s,c,exact,mode,limit):
    log=[]
    def observe(a,b):
        for v,key in ((a,"old"),(b,"new")):
            j,p,_=exact[key]["full"]
            assert v[0]-EPS<=j<=v[1]+EPS
            assert v[2]-EPS<=p<=v[3]+EPS
        log.append((a,b))
    m=Adaptive(c,limit,mode,observe)
    m.decide(s)
    t=m.log[0]
    assert m.used+reserve(s)<=limit and t["conflict"]
    assert len(log)==t["expanded"]+t["closed"]+1
    if t["retain"]:
        assert exact["full"][0]<0 and exact["full"][1]>0
    return t


@pytest.mark.parametrize("p,a",[(.75,.9),(.50,.70)])
def test_adaptive_and_reference(p,a):
    s,c=history(p,a)
    x=compare(s,c,"D3@v1","D6@v1")
    for mode in ("width","rate","floor","early"):
        d=check(s,c,x,mode,224)
        if mode=="rate":
            prior=make(mode,c,224)
            prior.decide(s)
            assert all(d[k]==prior.log[0][k] for k in ("bounds","extra","retain","abstain"))


def test_reserved_budget_preempts_search():
    s,c=history()
    m=make("early",c,8+reserve(s))
    assert m.decide(s).version_id=="D6@v1"
    assert m.log[0]["abstain"] and m.used==8
