from functools import lru_cache
import pytest
from dav.crest_span import bound,Scan,evaluate


def exhaustive(n,k,h):
    seq={tuple(int(a<=i<b) for i in range(n)) for a in range(n) for b in range(a,min(n,a+h)+1)}
    @lru_cache(None)
    def search(t,b,worlds):
        if t==n: return max(s for x,s in worlds)
        wait=search(t+1,b,tuple((x,s+x[t]) for x,s in worlds))
        if not b: return wait
        parts=[tuple((x,s) for x,s in worlds if x[t]==u) for u in (0,1)]
        buy=max(search(t+1,b-1,g) for g in parts if g)
        return min(wait,buy)
    return search(0,k,tuple((x,0) for x in sorted(seq)))


@pytest.mark.parametrize("n",range(1,8))
def test_adversary(n):
    for h in range(1,n+1):
        for k in range(n+1):
            z=bound(n,k,h)
            assert z==exhaustive(n,k,h)
            for a in range(n):
                for b in range(a,min(n,a+h)+1):
                    assert evaluate([int(a<=j<b) for j in range(n)],k,h)<=z


def test_observation():
    assert bound(168,84,56)==3
    scan=Scan(168,84,56)
    with pytest.raises(ValueError): scan.observe(True)
    assert [scan.buy() for _ in range(4)]==[False,False,False,True]
    with pytest.raises(ValueError): scan.buy()
    scan.observe(True)
    assert scan.buy()
    with pytest.raises(ValueError): bound(1,2,1)
