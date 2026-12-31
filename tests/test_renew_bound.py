from math import exp, comb
import pytest
from dav.renew_bound import Certificate, price, RATE, example


def test_hypergeom_and_sharp():
    for n in range(1, 20):
        for k in range(1, n+1):
            for eta in (.001, .018, .05):
                c = price(n, k, eta)
                for x in range(n+1):
                    mgf = sum(comb(x, y)*comb(n-x, k-y)*exp(eta*x-c*y)
                              for y in range(min(x, k)+1))/comb(n, k)
                    assert mgf <= 1+1e-10
                    if x == 1:
                        assert mgf == pytest.approx(1.)
    with pytest.raises(ValueError):
        price(150, 1, .01)


def stopped():
    b = Certificate()
    while b.allowed():
        b.write()
    with pytest.raises(RuntimeError):
        b.write()
    b.settle(b.batch(0), 0)
    return b


def test_old_reveals():
    for r in (0, 1, 3):
        b = stopped()
        k, eta = b.target(64, r)
        p = b.renew(k, eta)
        assert not b.allowed()
        b.settle(p, r)
        assert b.cash >= (1-RATE)*64
        for _ in range(64):
            b.write()
        with pytest.raises(ValueError):
            b.settle(p, r)
        b.settle(b.batch(2), 1)
        assert b.known == k+2 and b.bad == r+1
    assert example()["allowed"] >= 64


def test_delayed_prefix():
    b = Certificate()
    for _ in range(100):
        b.write()
    t = b.batch(1)
    for _ in range(40):
        b.write()
    with pytest.raises(RuntimeError):
        b.renew(3, .005)
    b.settle(t, 1)
    assert b.closed == 100 and b.upper == 140
    b.settle(b.batch(2), 0)
    b.settle(b.renew(137, .003), 2)
    assert b.upper == 3
    with pytest.raises(ValueError):
        b.target(0)


def test_full_and_repeat():
    c = stopped()
    initial = c.n
    c.settle(c.renew(5, .004), 3)
    before = c.lam
    p = c.renew(initial-5, .006)
    assert p.prior == 3
    c.settle(p, 0)
    assert c.upper == 3 and c.lam > before
    assert c.target(1) is None


def test_kl_minimum():
    from math import log
    from dav.renew_bound import L, limit
    c = stopped()
    for h in (1, 20, 60, 200, 400):
        w = limit(c.n)-(1-RATE)*h
        gap = c.bill+L-c.lam*w
        k, a = c.target(h, 1)
        assert a*w-price(c.n, k, a) >= gap
        q, p = (k-1)/c.n, 1/w
        assert q <= p or w*(p*log(p/q)+(1-p)*log((1-p)/(1-q))) < gap+1e-8
