from itertools import combinations, product
from dav.recur_flex import online,extend,move,setup,verify
from dav.recur_exact import Robust
import pytest


def test_flex_all():
    for n in range(2,10):
        for k in range(1,n):
            for l in (2,n//2+1,n):
                a=Robust(n,k,4,l)
                for x in product((0,1),repeat=n):
                    if sum(x)>l:
                        continue
                    mask=online(x,n,k,4,l)
                    assert len(mask)==n and sum(mask)==k
                    b=sum(v and not w for v,w in zip(x,(0,)+x))
                    if 1<=b<=4:
                        assert sum(v and not buy for v,buy in zip(x,mask))<=a.curve[b-1]


def test_first_action():
    for n in range(3,9):
        for k in range(1,n):
            family=setup(n,k,3,n//2+1)
            gold=set()
            for buys in combinations(range(n),k):
                g=[j-i-1 for i,j in zip((-1,)+buys,buys+(n,))]
                possible=True
                for b,d,m in family:
                    q=k-d+1
                    compressed=g[:q]+[sum(g[q:])]
                    possible &= q>=1 and sum(sorted(compressed,reverse=True)[:b])<=m
                if possible:
                    gold.add(g[0])
            assert {v for v in range(n-k+1) if extend(n-k,k,family,v)}==gold


def test_budget():
    class OnlyBuy:
        def __init__(self):
            self.seen=[]
        def __len__(self):
            return 48
        def __getitem__(self,i):
            self.seen.append(i)
            return int(9<i<19 or i>40)
    tape=OnlyBuy()
    mask=online(tape)
    assert tape.seen==[i for i,x in enumerate(mask) if x]
    assert len(tape.seen)==24
    with pytest.raises(ValueError):
        online([0]*47)
    assert verify(10,5,3,5)[1]>0
