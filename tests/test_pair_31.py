import numpy as np
import pytest
from dav.stability31 import Allowance,variability,BUDGET,TIE,make
from test_pair_30 import fork


def test_only_whole_episode_can_spend_allowance():
    a=Allowance(BUDGET)
    old=np.array([0.,2.,1.])
    for gap,expected in [(0.,1),(.006,1),(.006,0),(.003,1)]:
        i,prop,actual,keep=a.choose(old,np.array([1.+gap,1.,.5]))
        assert i==expected and prop==0 and actual==pytest.approx(gap)
        assert keep==(expected==1)
    assert a.left==pytest.approx(.001)


def test_tie_is_not_near():
    old=np.array([1.,0.])
    assert Allowance(TIE).choose(old,np.array([1.,1.0001]))[0]==1
    assert Allowance(BUDGET).choose(old,np.array([1.,1.0001]))[0]==0


def test_volatility():
    def path(loss):
        return [dict(loss=l,plan=[a,None]) for l,a in zip(loss,["verify","recover","stop"])]
    assert variability([])==(0.,0,0)
    assert variability(path([1.,.5,1.]))==(1.,1,2)
    assert variability(path([1.,.5,0.]))==(0.,1,2)
    assert variability(path([1.,.5,0.])[-1:])==(0.,0,0)


def test_shared_root():
    s,c=fork(2,True,5)
    ps=[make(u,c,96) for u in ("all","both","tie","stable")]
    for p in ps:
        p.decide(s)
    a,b,t,u=[p.log[0] for p in ps]
    for x in (t,u):
        assert x["proposed"]==b["plan"] and x["r1"]==a["plan"]
        assert x["opt"]-x["gain"]==pytest.approx(x["debit"],abs=1e-10)
        assert x["spent"]==a["spent"]==b["spent"]
