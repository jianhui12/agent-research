import pytest
import numpy as np
from dav.depth_cases34 import PARAMETERS,example
from dav.pair_v0935 import Sensitive,tail,reach,grid,base
from dav.tail_exact35 import exact,validate,worst
from test_pair_32 import history

def test_atoms_and_noncommutation():
    assert tail(np.array([100]),np.array([.02]))==pytest.approx(20.)
    assert worst([0.,100.],[.98,.02])==pytest.approx(20.)
    assert tail(np.array([10]),np.array([.5]))==10
    assert .5*tail(np.array([10]),np.array([1.]))==5
    assert tail(np.array([5,7]),np.array([.6,.1]))==pytest.approx(7.)

def test_reachable_masks():
    # Insufficient budget for both disjoint targets. A redundant superset costs more.
    x,h=grid((5,9))
    paid,l,u=reach((5,9),((1,2),(2,1),(3,4)),2,.1)
    assert list(x)==[0,9,5,14]
    np.testing.assert_allclose(paid,[0,.2,.1,5.2])
    assert l[0,3] and not l[-1,3] and not u[-1,0]
    paid,l,u=reach((5,9),(),0,.1)
    np.testing.assert_allclose(paid,x)
    assert (l==u).all()

def inspect(s,c,k,j,limit,modes):
    a,b=exact(s,c,k),exact(s,c,j)
    total=[]
    for mode in modes:
        checks=[]
        def observe(x,y):
            validate(x,a)
            validate(y,b)
            checks.append(1)
        engine=Sensitive(c,limit,mode,observe)
        act=engine.decide(s)
        z=engine.log[0]
        assert act.version_id==(k if z["retain"] else j)
        assert len(checks)==1+z["expanded"]+z["closed"]
        assert engine.used+base.reserve(s)<=limit
        assert not z["retain"] or (a["j"]<b["j"] and a["fail"]<b["fail"] and a["risk"]<=b["risk"]+1e-8)
        total.append(z)
    return a,b,total

@pytest.mark.parametrize("p",PARAMETERS)
def test_true_tail_reversals(p):
    s,c=example(p)
    a,b,rows=inspect(s,c,"B@v1","C@v1",96,("naive","cover","tail"))
    assert (a["j"]<b["j"] and a["risk"]>b["risk"])==(p in (5,10))
    if p==10:
        assert a["risk"]==pytest.approx(13.959)
        assert b["risk"]==pytest.approx(11.25)
    assert rows[-1]["retain"]==int(p>=25)
    assert rows[-1]["v_open"]>0

def test_imperfect_label_and_rollback():
    s,c=history()
    inspect(s,c,"D3@v1","D6@v1",224,("cover","tail"))

def test_reserve():
    s,c=history()
    p=Sensitive(c,8+base.reserve(s),"tail")
    assert p.decide(s).version_id=="D6@v1"
    assert p.used==8 and p.log[0]["abstain"]
