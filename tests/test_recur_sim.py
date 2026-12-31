import pytest
from random import Random
from itertools import product
from dav.recur_sim import (path,environment,prior,choose,change,one,jobs,ARMS,N,W,GROUPS)
from dav.recur_common import Gate


def test_keys():
    assert len({i for g,i,w in jobs()})==512 and len(jobs())*W*N==3145728
    assert all(w<4096 for _,_,w in jobs())


def test_markov():
    # 4 步固定概率模型，直接枚举所有潜在带和观测分支。
    def solve(rows,k):
        if not rows[0][0] or k==len(rows[0][0]):
            return 0
        defer=sum(q*x[0] for x,q in rows)+solve([(x[1:],q) for x,q in rows],k)
        if not k:
            return defer
        return min(defer,sum(solve([(x[1:],q) for x,q in rows if x[0]==a],k-1) for a in (0,1)))
    def chance(x):
        v=1/3 if x[0] else 2/3
        for i,j in zip(x,x[1:]):
            v*=((.875,.125),(.25,.75))[i][j]
        return v
    paths=[(x,chance(x)) for x in product((0,1),repeat=4)]
    for k in range(5):
        assert prior(4,k,2,1)[0]==pytest.approx(solve(paths,k))


@pytest.mark.parametrize("arm",ARMS[:6])
def test_nonanticipation(arm):
    bits=[int(i%5<2) for i in range(N)]
    mask=choose(arm,bits,Random(26))
    assert sum(mask)==N//2
    for i in range(N):
        y=bits[:]
        y[i]=1-y[i]
        z=choose(arm,y,Random(26))
        assert z[:i+1]==mask[:i+1]
        if not mask[i]:
            assert z==mask


def test_flow():
    for g in GROUPS:
        r=one((g,1001,1))
        assert all(x[0]+x[1]+x[2]==N and x[7]==2*N for x in r.values())
        assert all(x[3]<=24 and x[4]<=24 for a,x in r.items() if a!="all")
        assert r["regret"][:4]==r["dead"][:4]
        assert r["half_gate"][3]==0 and r["none"][3]==0
        assert r["first"][1]<=r["regret"][1]
        if g=="joint":
            assert r["all"][6]==16
        else:
            assert r["all"][6]==0


def test_veto():
    orders=[(i,0,0,0,0,0,1,1,True) for i in range(N)]
    assert path(orders,[True]*N,Gate(N,N),Random(0))[:6]==[0,0,N,1,1,1]
    assert path(orders,[True]*N,Gate(N,N,2),Random(0),1,2)[:6]==[0,2,N-2,4,4,2]
    rows=environment(779,"joint")
    assert all(row[5]==0 for row in rows)
    db=["pending"]
    change(1,db)
    with pytest.raises(ValueError):
        change(1,db)
