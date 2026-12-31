from math import exp, expm1, log
from itertools import product

import pytest
from dav.panel_risk import (Ledger, Interval, lower, price, WARM,
                            START, RATE, SENS, LAM, ALPHA, FPR)


def test_grid_tightness():
    for p, cap, q in product((0, .00001, .006, .010, .025, .25, .99, 1),
                             (0., .8, 1, 60, 150, 1e4), (0., .01, .25, .89, .93, 1)):
        b, c = price(p, cap, q)
        assert 0 <= b <= 1 and 0 <= c <= cap
        mgf = exp(LAM*(1-b))*(1+p*SENS*expm1(-LAM*c))
        assert mgf <= 1+1e-12
        assert b == 0 or mgf >= 1-1e-12
        for i in range(51):
            cc = i*cap/50
            bb = max(0., 1+log(1+p*SENS*expm1(-LAM*cc))/LAM)
            assert b+p*q*c <= bb+p*q*cc+1e-10
        r, t = lower(p)
        for x in (0, 1):
            assert exp(-LAM*(r+x))*(1+p*(1 if x else FPR)*expm1(LAM*t)) <= 1+1e-12


def test_reserve_reversal_and_quota():
    d = Ledger(3)
    for k in range(3):
        z = d.quote(.02, .02)
        assert z.b+z.c <= d.cash+RATE+1e-12
        assert d.post(k, z, 0.)
    held = d.d
    d.settle(2, "missing")
    d.settle(0, "bad")
    assert d.d == held
    d.settle(1, "clean")
    assert d.d < held
    assert d.quote(.02, .01).b == 1
    with pytest.raises(KeyError):
        d.settle(1, "clean")
    while z := d.quote(.02, .01):
        d.post(d.n, z, .99)
    assert 0 <= d.cash < 1 and d.spent == 3


def test_no_coverage():
    x = Interval()
    for _ in range(1000):
        x.add(0., False)
    assert x.bounds() == (0., 1000.)
    assert price(1., 8, .2, s=1.) == (0., 1.)
    assert WARM-1 < (START-log(ALPHA)/LAM)/(.1-RATE) <= WARM


def test_interval_delayed():
    x = Interval(groups=9)
    stakes = [x.add(.02, i % 50 == 0) for i in range(10000)]
    l0, u0 = x.bounds()
    for stake in stakes[::50][::-1][:170]:
        x.arrive(stake, "clean")
    assert x.bounds()[1] < u0
    for stake in stakes[:1500:50]:
        x.arrive(stake, "bad")
    assert x.bounds()[0] > l0


def test_no_reserve_can_go_negative():
    d = Ledger(4, "late")
    for i in range(4):
        d.post(i, d.quote(.02, .01), 0.)
    assert d.cash > 0
    for i in reversed(range(4)):
        d.settle(i, "bad")
    assert d.low < 0


@pytest.mark.parametrize("arg", [(-1, 2), (.1, -1), (2, 0), (0, float("inf"))])
def test_inputs(arg):
    with pytest.raises(ValueError):
        price(*arg)
