from math import log
import pytest


def ever(p, m, width=14):
    v = [1.] + [0.]*(width-1)
    for _ in range(m):
        v = [p*sum(v)] + [(1-p)*x for x in v[:-1]]
    return 1-sum(v)


def kl(p, q):
    return p*log(p/q)+(1-p)*log((1-p)/(1-q))


@pytest.mark.parametrize("p", [.30, .3125])
def test_many_windows(p):
    assert ever(p, 13) == pytest.approx(0)
    assert ever(p, 14) == pytest.approx((1-p)**14)
    assert .05 < ever(p, 128) < ever(p, 384)
    if p == .3125:
        assert ever(p, 128) == pytest.approx(.17922368767823427)
        assert ever(p, 384) == pytest.approx(.467171851896402)


def test_deadline_information():
    divergence = kl(.018, .30)
    assert kl(.90, .05)/divergence == pytest.approx(8.432947353)
    assert kl(.90, .05/12)/divergence == pytest.approx(16.353072417)
