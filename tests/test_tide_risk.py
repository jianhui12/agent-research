from math import exp
import pytest
from dav.tide_risk import Ledger, Calibrate, price, raise_rate, reviews


@pytest.mark.parametrize("s",[.15,.4,.8,.999])
@pytest.mark.parametrize("m",[1,8,25,57])
def test_all_populations(s,m):
    lam=.01
    if m*(1-exp(-lam))>=s:
        with pytest.raises(ValueError): price(m,lam,s)
        return
    a=price(m,lam,s)
    for x in range(m+1):
        val=exp(lam*x)*(1-s*x/m*(1-exp(-a)))
        assert val<=1+1e-10
        if x<=1:
            assert abs(val-1)<1e-10


@pytest.mark.parametrize("k",[0,2,19])
def test_uncharted(k):
    n,s,d=20,.63,.9
    eta=raise_rate(n,k,s,d)
    for b in range(n+1):
        m=max(0,b-k)
        assert exp(eta*(b-k))*(1-s*m/(n-k)*(1-exp(-d)))<=1+1e-12


def test_concurrent():
    b=Ledger()
    for _ in range(40): b.write()
    r=b.batch(.75)
    for _ in range(5): b.write()
    with pytest.raises(ValueError): b.review(.8)
    b.settle(r,0)
    assert (b.closed,b.n,b.seen)==(40,45,1)
    with pytest.raises(ValueError): b.settle(r,0)
    b.skip()
    r=b.review(.8)
    with pytest.raises(ValueError): b.write()
    b.settle(r,1)
    assert b.closed==45 and b.seen==2


def test_recovery():
    b=Ledger()
    while b.allowed(): b.write()
    b.skip()
    m=reviews(b,.7,48,500)
    assert 0<m<500
    for j in range(m):
        assert reviews(b,.7,48,500)==m-j
        b.settle(b.review(.7),0)
    assert reviews(b,.7,48,1)==0


def test_known():
    x=Calibrate()
    for _ in range(12): x.add(1)
    s=x.s
    assert 0<s<1
    for _ in range(10): x.add(0)
    assert x.s==s
