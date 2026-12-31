from random import Random
from dav.recur_fresh import select,METHODS,tasks,PROTECTED
from dav.recur_sim import jobs
from dav.recur_blind import miss_profile


def test_fresh():
    assert {i for _,i in tasks()}.isdisjoint(i for _,i,w in jobs())
    assert len({i for _,i in tasks()})==512


def test_frozen():
    assert [miss_profile(PROTECTED,b,16,4)[4] for b in (1,2,4,8)]==[13,15,16,16]


def test_blinded():
    r=Random(99)
    for a in METHODS:
        for _ in range(6):
            z=[r.getrandbits(1) for _ in range(48)]
            mask=select(a,z)
            assert sum(mask)==24
            for i in range(48):
                y=z[:]
                y[i]^=1
                assert select(a,y)[:i+1]==mask[:i+1]
    x=[0,0,1]+[0]*45
    assert select("exhaust",x)==[False]*2+[True]*24+[False]*22
