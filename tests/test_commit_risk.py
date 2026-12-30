from itertools import product
from math import comb

import pytest

from dav.commit_risk import channel, complete, envelope, inflate, joint_bounds, upper


def test_structure_is_necessary():
    assert complete((2, 0, 0, 1, 1, 2))
    for v in ((), (1,)*5, (None,)*6, (3,)*6, (False,)*6):
        assert not complete(v)


def test_approval_does_not_identify_risk():
    assert channel(.2, .2, .7) == pytest.approx((.6, .04, 1/15))
    assert channel(.2, .8, .55) == pytest.approx((.6, .16, 4/15))
    assert channel(.2, 0, 0) == (0, 0, None)
    assert joint_bounds(.2, .6) == (0, .2)
    assert joint_bounds(.7, .9) == pytest.approx((.6, .7))
    with pytest.raises(ValueError):
        envelope((0, 1), (.4, .5), (0, .5))
    box = ((.2, .3), (.4, .9), (.1, .5))
    risks = [channel(*x)[2] for x in product(*box)]
    assert envelope(*box) == (min(risks), max(risks))


def test_renewal_budget_reverses_the_preference():
    def value(a1, a0, s):
        mass, bad, _ = channel(.2, a1, a0)
        return mass - bad + .2 * (1 - a1) * s
    for s in [0., 4/11, 1.]:
        gap = value(.75, .75, s) - value(.2, .7, s)
        assert gap == pytest.approx(.04 - .11*s)


def test_tail_and_coverage_including_no_data():
    assert upper(0, 0, .05) == 1
    assert upper(0, 100, .05) == pytest.approx(1 - .05**.01)
    assert inflate(.2) == pytest.approx(1/3)
    for n in range(1, 20):
        for k in range(n):
            p = upper(k, n, .01)
            cdf = sum(comb(n, i) * p**i * (1-p)**(n-i) for i in range(k+1))
            assert cdf <= .01 + 1e-12
    for args in ((2, 1, .1), (-1, 1, .1), (0, 1, 0)):
        with pytest.raises(ValueError):
            upper(*args)
