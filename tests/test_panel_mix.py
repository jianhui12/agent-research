from math import isclose
import pytest
from dav.panel_mix import Lanes
from dav.panel_run import job


def test_out_of_order():
    b = Lanes()
    q, a = b.forecast(.7, 0, .03)
    assert isclose(q, (.018+.03+.004)/3)
    b.assign(0, .01, a)
    with pytest.raises(ValueError):
        b.assign(1, .01, a)
    _, c = b.forecast(.7, 0, .03)
    b.assign(1, .02, c)
    b.update(1, 1)
    with pytest.raises(RuntimeError):
        b.regret()
    assert b.weights[0] == (1/3,)*3
    assert b.max_busy == 2
    assert b.forecast(.7, 0, .03)[0] > q
    b.update(0, 0)
    assert b.forecast(.7, 0, .03)[0] < q
    with pytest.raises(KeyError):
        b.update(0, 0)


def test_mixture_bound():
    b = Lanes()
    for i in range(12000):
        _, a = b.forecast((i % 7)/7, i % 3, (i % 13)/13)
        b.assign(i, .01 if i % 3 else .04, a)
        b.update(i, int(i % 19 < 3))
    gap, bound = b.regret()
    assert gap <= bound and isclose(sum(b.weights[0]), 1.)
    with pytest.raises(ValueError):
        b.assign(0, .001, a)


@pytest.mark.parametrize("name", ["ordinary", "blind", "queues", "switch"])
def test_fresh(name):
    row = job((name, 561, 1800, 12, 28, "mix"))[3]
    assert not row["debt"]
    assert row["lanes"] == row["peak"]
    assert row["gap"] <= row["limit"]
    assert row["used"] <= 28 and row["htmass"] > 0
