from dav.tide_risk import raise_rate
from dav.tide_plan import charge,window,possible
from dav.renew_bound import limit
import pytest


@pytest.mark.parametrize("n,k",[(8192,0),(8192,298),(10100,430),(10000,1820)])
@pytest.mark.parametrize("s",[.32,.75,.99])
def test_charge(n,k,s):
    t=limit(n+144)-144
    def objective(d):
        return raise_rate(n,k,s,d)*(t-k)-.009*d if d else 0.
    assert objective(charge(n,k,s))+1e-11>=max(objective(i/200) for i in range(801))


def test_timing():
    assert 75<window(1,1)<window(1,2)<window(4,2)<=420
    assert not possible(110,117,[],-.0001,100)
    assert possible(110,117,[108],-.001,0)
    assert not possible(110,320,[],-1,8)
    assert possible(110,320,[],-1,32)
