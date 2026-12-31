from math import exp, comb
import pytest
from dav.relay_bank import Proxy, example, limit, GAMMA, envelope


def test_example():
    assert example()["space"] >= 48


def test_census_never_certifies_perfection():
    b = Proxy()
    for _ in range(120):
        b.write()
    b.settle(b.batch(120), 0)
    assert b.report_upper == 0 and b.upper == 8.
    for _ in range(50):
        b.write()
    p = b.batch(50)
    for _ in range(13):
        b.write()
    b.settle(p, 6)
    assert b.upper == 29. and b.n-b.closed == 13
    with pytest.raises(ValueError):
        b.settle(p, 6)


@pytest.mark.parametrize("n", [8, 19, 42])
def test_failure_branch(n):
    for k in range(1, n+1):
        for eta in (.012, .09):
            fee = envelope(n,k,eta)
            for x in range(n+1):
                zero = comb(n-x,k)/comb(n,k)
                assert GAMMA*zero*exp(eta*x-fee)+(1-GAMMA)*(1-zero) <= 1.00000001


@pytest.mark.parametrize("hits", [0, 1])
def test_prior_and_freeze(hits):
    b = Proxy()
    for _ in range(50):
        b.write()
    b.settle(b.batch(1), 1)
    while b.allowed():
        b.write()
    b.settle(b.batch(0), 0)
    k, eta = b.target(48)
    p = b.renew(k, eta)
    old = b.lam
    assert not b.allowed()
    b.settle(p, hits)
    assert b.bad == 1+hits and b.cash >= 0
    if hits:
        assert b.lam == old
    else:
        assert b.upper+48 <= limit(b.n+48)


def test_no_unearned_refund():
    b = Proxy()
    while b.allowed():
        b.write()
    b.settle(b.batch(0), 0)
    assert b.closed == 554 and not b.allowed()
    with pytest.raises(RuntimeError):
        b.write()
    with pytest.raises(ValueError):
        Proxy(sensitivity=0)
