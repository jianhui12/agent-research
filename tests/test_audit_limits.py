"""固定环境与策略随机化分支，精确核对审计必要性例子。"""
from fractions import Fraction as F
from itertools import product
from math import floor

from dav.audit_price import INTERCEPT, LAM, SLOPE, START, Account, price
from dav.audit_world import Law, World


def _world(index, dirty):
    law = Law(old=(0, 1, 0, 0) if dirty else (1, 0, 0, 0),
              sensitivity=(0,), fresh=0., quit=0., amend=0., missing=0.)
    return World(index, 677, law, budget=12)


def test_switch_invisible_until_independent_audit():
    for i, ops in product(range(4), ("AWR", "VTAWR", "AVTTTAWR", "VTAS")):
        good, bad = _world(i, False), _world(i, True)
        assert good.view() == bad.view()
        for action in ops:
            assert good.step(action) == bad.step(action)
            assert good.view() == bad.view()
        assert good.metrics()["wrong"] == 0
        assert bad.metrics()["wrong"] == int("W" in ops)
    good, bad = _world(0, False), _world(0, True)
    assert good.step("A") == bad.step("A") == "yes"
    assert (good.step("I"), bad.step("I")) == ("clean", "old")
    assert not good.view()["ticket"] and not bad.view()["ticket"]


def _blocks(r, intercept, count):
    w = [0]
    for _ in range(count):
        w.append(floor((w[-1]+intercept)/(1-r))+1)
    return w


def _path(w, switch, chosen):
    """不读隐藏指标来选动作。终止时用真实误写数评估是否曾越界。"""
    writes = wrong = audits = 0
    crossed = False
    if chosen is None:
        return 0, 0, False
    for i in range(w[-1]):
        world = _world(i, switch is not None and writes >= w[switch])
        assert world.step("A") == "yes"
        if writes == w[chosen]:
            result = world.step("I")
            audits += 1
            if result == "old":
                assert world.step("S") == "stop"
                break
            assert result == "clean" and world.step("A") == "yes"
        assert world.step("W") == "written"
        assert world.step("R") == "receipt"
        m = world.metrics()
        writes += m["writes"]
        wrong += m["wrong"]
        crossed |= 10*wrong > writes+10
    return writes, audits, crossed


def test_finite_block_bound_attained_for_five_switches():
    r, intercept, delta = F(1, 10), 1, F(1, 20)
    count, cap = 5, 1
    w = _blocks(r, intercept, count)
    assert w == [0, 2, 4, 6, 8, 11]
    for start, end in zip(w, w[1:]):
        assert end-1-start <= r*(end-1)+intercept
        assert end-start > r*end+intercept
    eta = count*delta/(count-cap)
    assert eta == F(1, 16)
    branches = [(None, 1-eta)] + [(j, eta/count) for j in range(count)]
    assert sum(p for _, p in branches) == 1
    for switch in (None, *range(count)):
        reached = failed = used = F(0)
        for chosen, mass in branches:
            n, audits, crossed = _path(w, switch, chosen)
            assert audits <= cap
            reached += mass*(n >= w[-1])
            failed += mass*crossed
            used += mass*audits
        if switch is None:
            assert reached == eta and failed == 0
            assert used == count*(reached-delta)
        else:
            assert failed == delta


def test_price_specific_linear_limit():
    lam, m, rho = map(lambda value: F(str(value)), (LAM, START, SLOPE))
    assert (m+1+1/lam)/(1-rho) == F(238600, 3927) < 61
    assert _blocks(rho, F(str(INTERCEPT)), 1) == [0, 111]
    for p, q, limit in product((0., .01, .04, .2, .9, 1.), (0., .5, 1.), (0., 1., 32.)):
        b = price(p, q, limit).direct
        assert (1-p)*(1-b) <= p/LAM+1e-12
    account = Account(0)
    for _ in range(34):
        plan = account.quote(.1, .2)
        assert plan.p == 0 and plan.direct == 1
        account.post(plan, "written")
    assert account.quote(.1, .2) is None
