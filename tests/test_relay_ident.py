import pytest
from math import exp
from dav.relay_ident import identified, channel, necessary, kld


@pytest.mark.parametrize("s,f", [(0, 1), (0, .04), (.85, .04), (.75, .4), (1, 0)])
def test_sharp(s, f):
    for i in range(101):
        q = i/100
        l, h = identified(q, s, f)
        assert 0 <= l <= h <= 1
        for p in (l, h):
            assert s*p <= q+1e-10 and q <= p+(1-p)*f+1e-10
        for j in range(101):
            p = j/100
            assert (l-1e-9 <= p <= h+1e-9) == (s*p <= q+1e-9 and q <= p+(1-p)*f+1e-9)


@pytest.mark.parametrize("s", [.2, .7, .85, .999])
def test_compensator(s):
    for eta in (.01, .2, 1, 5):
        coef, extra = channel(s, eta)
        assert (1-s+s*exp(-eta))*exp(eta*coef) == pytest.approx(1)
        assert exp(-eta*extra) == pytest.approx(.005)
    a, b = channel(.85)
    assert a >= .75 and b <= 6


def test_impossibility():
    assert identified(.07, 0, 1) == (0., 1.)
    assert necessary(10, s=.12, f=.02)["samples"] is None
    assert necessary(10)["samples"] > necessary(1)["samples"] > 0
    assert kld(.06, .06) == 0
    with pytest.raises(ValueError):
        identified(-.01, 0, 1)
    with pytest.raises(ValueError):
        channel(.9, alpha=1)
    with pytest.raises(ValueError):
        necessary(0)
