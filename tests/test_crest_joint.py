"""逐动作穷举不采用生产代码的余额压缩或延后单查规则。"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product

import pytest

from dav.crest_joint import Case, enumerate_case, examples, kink, lower, matched, optimal
from dav.tide_joint import timed


def oracle(case):
    """一整个复核期。按各生成时刻保留当前计数，允许多买或提前买私有报告。"""
    assert sum(case.ends) == 1

    @lru_cache(None)
    def f(i, remaining, h, counts):
        choices = []
        if remaining:
            p = case.q[i]
            win = f(i, remaining-1, h+1, counts[:-1]+(counts[-1]+1,))
            lose = f(i, remaining-1, h, counts)
            choices.append(case.price[i]+p*win+(1-p)*lose)
        # 同时购买全部本时隙私有证据。私有反馈在参考分布下确定。
        for hist in range(case.history[-1]+1):
            if h+hist < case.history[i]:
                continue
            for live in range(sum(case.starts)+1):
                now = counts[:-1]+(counts[-1]+live,)
                if case.ends[i]:
                    if all(sum(now[r:]) >= sum(case.starts[r:]) for r in range(i+1)):
                        choices.append(Q(hist+live))
                else:
                    choices.append(hist+live+f(i+1, case.slots[i+1], h+hist, now+(0,)))
        return min(choices)
    return f(0, case.slots[0], 0, (0,))


@pytest.mark.parametrize("g", list(product((0, 1), repeat=2)))
@pytest.mark.parametrize("h", [(0, 0), (0, 1), (1, 1), (1, 2)])
def test_compare_uncompressed(g, h):
    for prices in ((.75, 1), (1, .75), (.75, .75)):
        case = Case(h, g, (1, 2), (.5, .75), prices, (False, True))
        assert optimal(case)[0] == oracle(case)


@pytest.mark.parametrize("end", [False, True])
def test_prefix_cut_and_stochastic_bottleneck(end):
    for bits in product((0, 1), repeat=6):
        a, b, c, d, e, f = bits
        case = Case((a, a+b), (c, d), (e, f), (.5, .5), (.75, .75), (end, True))
        z = timed(case.history, case.starts, case.slots, case.ends, share=.5, cost=.75)
        assert lower(case) == z["cost"]
        r = enumerate_case(case)
        assert r["arms"]["optimal"][0] == r["arms"]["first"][0] == r["revealed_capacity"]
        assert matched(case, case.slots) <= min(a+b, c+d, e+f)


def test_attainability_and_sqrt():
    ok = enumerate_case(examples()["contact"])
    assert ok["gap"] == 0
    assert ok["information"] == 5.875
    diff = enumerate_case(examples()["kink"])
    assert diff["gap"] == kink(1)[3] == .158203125
    assert 0 < kink(16)[4] < kink(4)[4]
    for m in (1, 2, 3, 5):
        case = Case((3*m,), (3*m,), (4*m,), (.75,), (1.125,), (True,))
        assert float(optimal(case)[0]) == pytest.approx(kink(m)[2])


def test_strict_online_gap():
    r = enumerate_case(examples()["forecast"])
    assert r["arms"]["first"][0] == 1.5
    assert r["information"] == r["revealed_capacity"] == 1.125
    assert r["arms"]["optimal"][0] == 1.25


def test_clock():
    late = enumerate_case(examples()["late"])
    assert late["arms"]["early"][2] > 0
    assert late["nominal_early"] < late["arms"]["optimal"][0]
    assert late["arms"]["early"][0] > late["arms"]["optimal"][0]


@pytest.mark.parametrize("key,value", [("history", (2, 1)), ("slots", (-1, 1)),
                                       ("q", (0, .8)), ("price", (.7, .7)),
                                       ("starts", (2,)), ("ends", (False, False))])
def test_reject(key, value):
    data = vars(examples()["forecast"]).copy()
    data[key] = value
    with pytest.raises(ValueError):
        Case(**data)
