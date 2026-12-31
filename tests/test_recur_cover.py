from itertools import combinations,product
from dav.recur_cover import find,optimum,Protected,advance,cut
from dav.recur_blind import miss_profile
from dav.recur_exact import minimax


def vectors(n,k):
    for z in combinations(range(n),k):
        yield tuple(b-a-1 for a,b in zip((-1,)+z,z+(n,)))


def test_tight_blocks():
    for g in product(range(3),repeat=5):
        for b,c in ((1,0),(1,2),(2,1),(2,2),(3,0)):
            st=((0,)*((b+1)*(c+1)),)*2
            for x in g:
                st=advance(st,x,b,c)
            val=max(sum(g[i] for i in z) for z in combinations(range(5),b+c)
                    if sum(i-1 not in z for i in z)<=b)
            assert val==st[0][-1]


def test_cover():
    for n in range(1,7):
        for k in range(n+1):
            gaps=list(vectors(n,k))
            for b in range(1,min(3,n)+1):
                for l in range(1,n+1):
                    p=[miss_profile(g,b,l,k) for g in gaps]
                    for c in range(k+1):
                        v=min(a[c] for a in p)
                        assert optimum(n,k,b,l,c)[0]==v
                        if not c:
                            assert v==minimax(n,k,b,l)


def test_unknown():
    for k in (1,2,3,5):
        family=[(1,4,0),(1,5,1),(2,6,1),(3,4,0)]
        a=Protected(9,k,family)
        assert a.regret==min(max(miss_profile(g,b,l,c)[-1]-v
                for (b,l,c),v in zip(family,a.best)) for g in vectors(9,k))
        assert sum(a.gaps)==9-k


def test_order_matters():
    assert optimum(7,3,1,4,1)[0]==3
    assert find(7,3,[(1,4,1,2)])[0] is None
    assert cut(48,24,2,16,2,16) is None
