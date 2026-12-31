import math
import random

import pytest

from dav.audit_price import Account, price, factor, LAM, WARM, SLOPE, INTERCEPT


def test_local_certificate_over_grid():
    for p in (0., .001, .05, .12, .8, .9999, 1.):
        for q in (0., .1, .6, .99, 1.):
            for limit in (0., .01, .8, 8., 35., 120.):
                a = price(p, q, limit)
                assert 0 <= a.direct <= 1 and 0 <= a.hit <= limit+1e-7
                assert factor(a, 0) <= 1+1e-12
                assert abs(factor(a, 1)-1) < 1e-11


def test_optimum_vs_feasible_grid():
    for p in (.02, .06, .12, .95):
        for q in (.01, .3, .7, .99, 1.):
            _, b, c = price(p, q, 22.)
            for j in range(101):
                y = (1-(1-p)*math.exp(LAM*(1-j/100)))/p
                if y <= 0 or -math.log(y) > LAM*22:
                    continue
                assert (1-p)*b+p*q*c <= (1-p)*j/100-p*q*math.log(y)/LAM+1e-8


def test_guard_near_exhaustion_and_no_audits():
    g = Account(1)
    for _ in range(34):
        g.post(g.quote(.5, 1.), "written")
    plan = g.quote(.5, 1.)
    assert .89 < plan.p < 1 and plan.direct < .28
    g.post(plan, "written")
    assert g.floor >= 0
    h = Account(0)
    while h.quote(.1, 0.):
        h.post(h.quote(.1, 0.), "written")
    assert h.writes == 34 and h.floor >= 0
    assert (WARM-1)*(.10-SLOPE) < INTERCEPT <= WARM*(.10-SLOPE)


def test_hard_cap_and_fail_closed():
    rng = random.Random(1337)
    for m in (3, 120, 1000):
        g = Account(m)
        for i in range(2048):
            a = g.quote(rng.uniform(.04, .17), rng.random())
            if a is None:
                break
            if rng.random() < a.p:
                g.post(a, "missing" if i%2 else "both")
            else:
                g.post(a, "written")
            assert g.left >= 0 and g.floor >= 0
            assert g.upper() <= INTERCEPT+SLOPE*g.writes+1e-8
    with pytest.raises(ValueError):
        price(.001, .1, 1., .1)
