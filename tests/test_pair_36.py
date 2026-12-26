import numpy as np
import pytest
from dav.depth_cases34 import example,PARAMETERS
from dav.pair_v0936 import Ordered,base,MODES,envelopes,suffix
from dav.excess_audit36 import reference,check,mix_gap
from dav.tail_exact35 import exact
from test_pair_32 import history

def test_simultaneous_upper():
    h=np.array([20.,40.,60.])
    a=np.zeros(3)
    b=np.array([.5,.5,1/3])
    low,high=envelopes(h,a,b,0.,20.)
    assert suffix(np.diff(np.r_[0.,h]),b)[1]>15
    np.testing.assert_allclose(high,[20.,40/3,20/3])
    np.testing.assert_allclose(low,0.)

def test_mean_floor_and_monotonicity():
    h=np.array([1.,4.,5.])
    a=np.zeros(3)
    b=np.array([.8,.7,.5])
    low,high=envelopes(h,a,b,2.,3.)
    np.testing.assert_allclose(low,[2.,1.2,0.])
    assert (low<=high).all()
    with pytest.raises(ArithmeticError):
        envelopes(h,a,b,4.,5.)

def test_common_background_counterexample():
    a=dict(support=[0,20,40,60],prob=[.94,.04,0,.02])
    b=dict(support=[0,20,40,60],prob=[.92,0,.08,0])
    assert mix_gap(a,b,1.)<0 and mix_gap(a,b,.5)>0
    assert mix_gap(a,b,0.)==pytest.approx(.4)

def inspect(s,c,k,j,limit):
    a,b=exact(s,c,k),exact(s,c,j)
    ref=reference(a,b)
    rows=[]
    for mode in MODES:
        seen=[]
        def verify(x,y):
            check(x,a)
            check(y,b)
            seen.append(1)
        p=Ordered(c,limit,mode,verify)
        act=p.decide(s)
        z=p.log[0]
        assert act.version_id==(k if z['retain'] else j)
        assert len(seen)==1+z['expanded']+z['closed']
        assert p.used+base.reserve(s)<=limit
        assert not z['retain'] or ref["eligible"]
        assert not z['reused'] or mode!="raw"
        assert not z['retain'] or mode!="point" or ref["fosd"]
        rows.append(z)
    return ref,rows

@pytest.mark.parametrize("p",PARAMETERS)
def test_exact_thresholds(p):
    s,c=example(p)
    ref,z=inspect(s,c,"B@v1","C@v1",96)
    assert ref["eligible"]==(p==35)
    assert z[0]["retain"]==0 and z[-1]["retain"]==int(p==35)
    if p>=25:
        assert [x<=1e-9 for x in ref['mix']]==[p==35,p==35,p>=30,True,True]

def test_rollbacks():
    s,c=history()
    ref,z=inspect(s,c,"D3@v1","D6@v1",224)
    assert z[-1]['reused']>0 and ref['eligible']

def test_incomplete_is_not_approval():
    s,c=history()
    p=Ordered(c,8+base.reserve(s),"sharp")
    assert p.decide(s).version_id=="D6@v1"
    assert p.used==8 and p.log[0]['abstain']
