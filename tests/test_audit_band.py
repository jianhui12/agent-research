from math import exp
import itertools

import pytest

from dav.audit_band import Band, log_factor


def test_exact_factors_at_all_corners():
    for p, y, m, theta in itertools.product((.08, .15, .77, 1.), (0, 1),
                                          (0., .45, 1.), (.075, -.075)):
        e = p*exp(log_factor(p, y, m, theta))+(1-p)*exp(theta*(y-m))
        assert e == pytest.approx(1., abs=1e-12)


def test_visible_band_has_no_argument_for_direct_outcomes():
    b = Band()
    assert b.update(.25, .125, "written") == (-.25, .75)
    b.update(.9, .1, "clean")
    assert b.n == 2 and b.direct == 1 and b.pred == .25
    with pytest.raises(ValueError):
        b.update(.45, 0., "written")


def test_constant_all_clean_eventually_rules_out_large_positive_bias():
    b = Band()
    for _ in range(300):
        b.update(.1, .125, "clean")
        for _ in range(7):
            b.update(.1, .125, "written")
    assert b.lo <= -b.pred <= b.hi < 0.
    assert b.hi-b.lo < 90


def test_grid_budget_is_conservative():
    b = Band()
    assert sum(exp(-cut) for _, cut in b.grid) < .05
