from math import exp, comb, log
import pytest
from dav.renew_branch import Branch, GAMMA, envelope
from dav.renew_bound import RATE


def test_increment():
    for n in range(2, 23):
        for k in range(1, n+1):
            for eta in (.0001, .1, .9):
                psi = envelope(n, k, eta)
                scores = []
                for x in range(n+1):
                    f = comb(n-x, k)/comb(n, k)
                    mgf = GAMMA*f*exp(eta*x-psi)+(1-GAMMA)*(1-f)
                    assert mgf <= 1+1e-10
                    if f:
                        scores.append(eta*x+log(f))
                assert psi == pytest.approx(max(scores), abs=2e-9)


def test_failure_then_success():
    d = Branch()
    while d.allowed():
        d.write()
    d.settle(d.batch(0), 0)
    old = d.lam
    q = d.renew(*d.target(64))
    d.settle(q, 1)
    assert d.lam == old and d.cash < 64*(1-RATE)
    assert d.upper <= d.n-(q.k-1)
    assert d.allowed() == (q.k > 1)
    p = d.renew(*d.target(64))
    d.settle(p, 0)
    assert d.lam > old and d.cash >= 64*(1-RATE)
    with pytest.raises(ValueError):
        d.settle(p, 0)
