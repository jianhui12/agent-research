from math import exp,log
import pytest
from dav.relay_price import Budget,quote,guard,capacity


@pytest.mark.parametrize("m",[1,5,64,90,94,105,155])
@pytest.mark.parametrize("lam",[.0108,.075])
def test_discrete(m,lam):
    for p in (.003,.03,.45):
        a,b=quote(m,lam,p)
        values = [exp(lam*x-a)*(1-x/m+x/m*exp(-b)) for x in range(m+1)]
        assert 1-1e-8 < max(values) <= 1
        for j in range(201):
            u=j/10
            cost=max(lam*x+log(1-x/m+x/m*exp(-u)) for x in range(m+1))
            assert guard(m,lam,u)[0]==pytest.approx(cost)
            assert a+p*b <= cost+p*u+1e-8


def test_crossing():
    b=Budget()
    m=b.size(384)
    assert m>capacity(b.lam,b.s,False)
    assert m*b.lam>1
    for _ in range(m):
        b.write()
    old=b.bill
    q=b.batch(1)
    b.settle(q,0)
    assert b.bill>old
    with pytest.raises(ValueError):
        b.settle(q,0)


def test_outstanding():
    b=Budget()
    for _ in range(48):
        b.write()
    p=b.batch(1)
    for _ in range(8):
        b.write()
    b.settle(p,1)
    assert b.n-b.closed==8 and b.known==1
