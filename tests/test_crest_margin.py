"""用逐带全动作下界和逐次真实扣款上界独立核查。"""
from fractions import Fraction as Q
from itertools import product
from math import prod

import pytest

from dav.crest_joint import Case, kink, optimal
from dav.crest_margin import execute, solve, two_slots


class Draw:
    def __init__(self, result):
        self.result = result

    def randrange(self, size):
        return 0 if self.result else size-1


def primal(s):
    """在所有抽签和交付路径上运行在线策略，直接加总每次实际购买费用。"""
    q, alpha = s["q"], s["p_right"]
    bill = old = live = Q(0)
    for pick, weight in ((True, alpha), (False, 1-alpha)):
        if not weight:
            continue
        for tape in product((0, 1), repeat=s["slots"]):
            p = weight*prod(q if x else 1-q for x in tape)
            consume = iter(tape)
            a = execute(s, Draw(pick), lambda: next(consume))
            assert a["delivered"] == sum(tape[:a["attempts"]])
            bill += p*a["cost"]
            old += p*Q(2)**(-a["history_private"]-a["delivered"])
            live += p*Q(2)**(-a["live_private"]-a["delivered"])
    assert old == Q(2)**(-s["history"]) and live == Q(2)**(-s["live"])
    return bill


def dual(s):
    """见到交付总数后任选联合数和两侧单查数。多枚举一个冗余私有判决。"""
    q, c = s["q"], s["price"]
    h, g = s["history"], s["live"]
    a, b = (1, s["lam"]) if h >= g else (s["lam"], 1)
    bound = Q(0)
    for tape in product((0, 1), repeat=s["slots"]):
        p = prod(q if x else 1-q for x in tape)
        bound += p*min(c/q*k + i + j + a*(Q(2)**(h-k-i)-1) + b*(Q(2)**(g-k-j)-1)
                       for k in range(sum(tape)+1) for i in range(h+2) for j in range(g+2))
    return bound


@pytest.mark.parametrize("h,g", list(product(range(4), repeat=2)))
def test_primal_dual(h, g):
    for u, q, cost in ((0, 1, 1), (2, 1, 1), (3, .5, .5), (3, .5, 1),
                       (3, .5, .625), (2, .75, .9375), (3, .25, .375)):
        s = solve(h, g, u, q, cost)
        d = Case((h,), (g,), (u,), (q,), (cost,), (True,))
        assert s["marginal"] == primal(s) == dual(s) == s["dual"]
        assert s["conditional"] == optimal(d)[0]
        if h == g or cost >= 1.5*q:
            assert s["conditional"] == s["marginal"]


def test_strict_middle():
    a = solve(2, 1, 2, .5, .625)
    assert a["information"] == Q(9, 4)
    assert a["marginal"] == Q(19, 8)
    assert a["conditional"] == Q(39, 16)
    assert a["p_right"] == Q(1, 2) and a["lam"] == 1
    b = solve(1, 2, 2, .75, .9375)
    assert b["p_right"] == Q(2, 9) and b["lam"] == Q(1, 2)
    assert b["marginal"] == Q(145, 64)


def test_second_period_counterexample():
    assert two_slots() == dict(upper=Q(15, 4), lower=Q(15, 4), conditional=Q(121, 32),
                               history=Q(1, 4), first=Q(1, 4), last=Q(25, 64), miss=Q(1, 16))


@pytest.mark.parametrize("m", (1, 2, 8, 16))
def test_kink_marginal(m):
    s = solve(3*m, 3*m, 4*m, Q(3, 4), Q(9, 8))
    assert s["marginal"] == s["conditional"]
    assert float(s["marginal"]-s["information"]) == pytest.approx(kink(m)[3])


def test_expected_repair_price():
    # 一个门槛只要归一风险的均值不超过 1，非负补查量的均值就至多 1/2。
    for k in range(8):
        for n in range(16):
            assert 2*max(0, k-n) <= Q(2)**(k-n)


@pytest.mark.parametrize("arg", [(-1, 2, 3, 1, 1), (1, 1, -1, 1, 1), (1, 1, 3, 0, 0),
                                 (1, 1, 3, .5, 1.1), (1, 1, 3, 1, .5)])
def test_invalid(arg):
    with pytest.raises(ValueError):
        solve(*arg)
