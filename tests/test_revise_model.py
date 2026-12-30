from itertools import product

import pytest

from dav.revise_model import REGIMES, advance, kernel, mismatch, prior


@pytest.mark.parametrize("model", REGIMES)
def test_mass_is_preserved_until_exit(model):
    for b, a in product((0, 1), "PVA"):
        mass = prior(model, b)
        assert sum(mass) == pytest.approx(1)
        for k, t in product(range(4), range(2)):
            d = kernel(model, a, k, t)
            assert abs(sum(d.values())-1) < 1e-14 and min(d.values()) >= 0
            if not k:
                assert d["change"] == 0
            elif t and a != "V":
                assert d == kernel(model, a, 0, t)
        available = kernel(model, a, 0, 0)
        assert sum(sum(advance(mass, model, a, r)) for r in available
                   if r != "quit") == pytest.approx(1-available["quit"])


def test_hidden_corrections_remain_and_old_approvals_carry_no_new_authority():
    row = prior("quiet", 0)
    for i in range(3):
        row = advance(row, "quiet", "V", "change")
        assert sum(row) > 0 and (mismatch(row) > 0) == (i < 2)
    assert mismatch(advance(row, "quiet", "V", "change")) is None


def test_signal_reversal_and_mixture_are_trajectory_level():
    for b in range(2):
        assert prior("base", b) == prior("flip", 1-b)
        def path(m):
            u = prior(m, b)
            for a, r in (("P", "same"), ("V", "change"), ("A", "yes")):
                u = advance(u, m, a, r)
            return u
        assert path("blend") == pytest.approx(tuple(
            (x+y)/2 for x, y in zip(path("base"), path("flip"))))
