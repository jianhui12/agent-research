from itertools import product

import pytest

from dav.stream_guard import Alarm, Guard, charges
from dav.stream_math import factor, study


@pytest.mark.parametrize("robust", [False, True])
def test_conditional_expectation_and_reserve(robust):
    for a, d, wrong in product((.15, .2, .4, .75, .99, 1.), (.46, .71, .93), (True, False)):
        for q in ((0, .15, .35, 1.) if robust else (0., .04, .15)):
            assert factor(a, q, d, robust, wrong) <= 1+1e-13
    g = Guard(robust)
    for i in range(100):
        a = g.quote(.04)
        assert charges(a, robust)[0] <= .35*g.balance+1e-9
        g.register(a, "change")
        assert g.balance >= 0
    assert g.quote(0.) > .999
    assert g.writes == 0
    g.structural(3)
    assert g.writes == 1 and g.quote(.12) < 1
    assert study()["writes_for_ten_percent"] == 2271


def test_misspecification_and_illegal_operations():
    assert factor(.30, .70, .46, False) > 1
    assert factor(.30, .70, .46, True) <= 1+1e-14
    g = Guard()
    for fn in (lambda: g.register(1, "written"), lambda: g.register(.5, "yes"),
               lambda: charges(.01), lambda: g.structural(2)):
        with pytest.raises(ValueError):
            fn()


def test_time_uniform_alarm_by_all_starts():
    events = ["fixed", "clear", "fixed", "quit", "unsure", "clear", "fixed"]
    a = Alarm()
    lr = []
    for clock, reply in enumerate(events):
        a.update(reply, clock)
        if reply != "quit":
            lr.append(.55/.85 if reply == "fixed" else .45/.15)
        total = 0.
        for j in range(len(lr)):
            x = 1/((j+1)*(j+2))
            for y in lr[j:]:
                x *= y
            total += x
        assert a.n == len(lr)
        assert a.capital == pytest.approx(total)
    for i in range(50):
        a.update("clear", 100+i)
    when = a.flag
    assert when is not None
    a.update("fixed", 999)
    assert a.flag == when


def test_anytime_small_null_tree():
    # 精确遍历 12 次留存对照的二元结果。
    p = 0.
    for bits in product((0, 1), repeat=12):
        a = Alarm(alpha=.05)
        for j, y in enumerate(bits):
            a.update("fixed" if y else "unsure", j)
        if a.flag is not None:
            p += .85**sum(bits)*.15**(12-sum(bits))
    assert 0 < p <= .05+1e-10
