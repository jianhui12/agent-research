"""从行动树与观测树两侧核对有限期风险公式。"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb
import pytest

from dav.recur_common import (
    Gate, coin_exact, coin_risk, curve_exact, fixed_exact, fixed_risk,
    min_checks, min_loss, report,
)


def _worst(n, k, curve, blind, s):
    """环境看到每次已用名额、全部真值和响应，再选下一单。"""
    @lru_cache(None)
    def reach(left, tickets, misses, flags, free):
        if flags >= len(curve):
            return F(0)
        if misses > curve[flags]:
            return F(1)
        if left == 0:
            return F(0)
        actions = [(0, 0, 0), (0, 0, 1), (1, 0, s), (1, 0, 1)]
        if free:
            actions += [(1, 1, 0), (1, 1, 1)]
        best = F(0)
        for bad, hidden, p in actions:
            total = F(0)
            if left > tickets:
                total += (left-tickets)*reach(left-1, tickets, misses+bad,
                                              flags, free-hidden)
            if tickets:
                total += tickets*(
                    p*reach(left-1, tickets-1, misses, flags+1, free-hidden)
                    + (1-p)*reach(left-1, tickets-1, misses+bad, flags, free-hidden))
            best = max(best, total/left)
        return best

    return reach(n, k, 0, 0, blind)


def _best_under_prior(n, k, m, alarms, blind):
    """暴力展开等概率潜在世界，检出率 1/2。只允许依据可见红单来选后续动作。"""
    j = min(n, m+alarms)
    worlds = []
    for errors in combinations(range(n), j):
        for hidden in combinations(errors, min(j, blind)):
            eligible = sorted(set(errors)-set(hidden))
            for reports in product((0, 1), repeat=len(eligible)):
                flags = {i for i, r in zip(eligible, reports) if r}
                worlds.append((set(errors), flags))

    def choose(t, left, red, alive):
        if not alive:
            return 0
        if t == n or red == alarms:
            return sum(len(bad.intersection(range(t)))-red > m for bad, _ in alive)
        skip = choose(t+1, left, red, alive)
        if not left:
            return skip
        buy = sum(choose(t+1, left-1, red+y, [w for w in alive if (t in w[1]) == y])
                  for y in (0, 1))
        return min(skip, buy)

    return F(choose(0, k, 0, worlds), len(worlds))


@pytest.mark.parametrize("n", range(1, 7))
def test_maximally_adaptive_environment(n):
    for k, a, b, s in product(range(n+1), (1, 2), (0, 1), (F(1, 2), F(1))):
        for m in range(n):
            assert _worst(n, k, (m,)*a, b, s) == fixed_exact(n, k, m, a, b, s)


@pytest.mark.parametrize("n", range(1, 5))
def test_all_observable_audit_policies(n):
    for k, m, a, b in product(range(n+1), range(n), (1, 2, 3), (0, 1)):
        assert _best_under_prior(n, k, m, a, b) == fixed_exact(n, k, m, a, b, .5)


@pytest.mark.parametrize("curve", [(0, 1), (0, 1, 3), (1, 1, 2), (2, 4, 4, 6)])
def test_adaptive_crossing(curve):
    for k, b, s in product(range(8), (0, 1, 2), (F(0), F(2, 3), F(1))):
        assert _worst(7, k, curve, b, s) == curve_exact(7, k, curve, b, s)


def test_simultaneous_crossing_exceeds_pointwise():
    assert fixed_exact(4, 2, 0) == fixed_exact(4, 2, 1, 2) == F(1, 2)
    assert curve_exact(4, 2, (0, 1)) == F(2, 3)


def test_canonical_cuts():
    assert fixed_exact(48, 24, 4) == F(comb(24, 5), comb(48, 5))
    assert min_loss(48, 24, .05) == 4
    assert min_loss(48, 24, .05, blind=2) == 6
    assert min_loss(48, 24, .05, alerts=2, blind=2) == 7
    assert min_checks(48, 0, .05) == 46
    assert min_checks(48, 0, .05, s=.8) is None
    assert min_loss(48, 48, .05, s=0) == 48
    assert fixed_risk(48, 24, 48) == fixed_risk(0, 0, 0) == 0
    assert coin_exact(.5, 4) == F(1, 32)
    assert coin_risk(.5, 4, blind=2) == .125
    assert len(report()["cuts48"]) == 12


def test_hard_budget():
    for seq in product(range(4), range(3), range(2), range(1)):
        g = Gate(4, 2)
        for ticket in seq:
            g.draw_int(ticket)
            assert g.finish(False)
        assert g.used == 2 and g.seen == 4 and g.closed
        assert g.draw(.25) is None


def test_veto_before_writing():
    g = Gate(8, 6, alerts=2)
    assert g.draw(.5) and not g.finish(True)
    assert g.draw(.95) is False and g.finish(False)
    assert g.draw(0) and not g.finish(True)
    assert (g.seen, g.used, g.flags) == (3, 2, 2)
    assert g.draw(0) is None
    c = Gate(8, 1, mode="coin", rate=.3)
    assert c.draw(.5) is False and c.finish(False)
    assert c.draw(0) and c.finish(False) and c.closed
    assert Gate(9, 0, mode="coin", rate=.2).draw(.1) is None


def test_leaking_current_decision_breaks_the_theorem():
    g = Gate(48, 24)
    wrong = 0
    for i in range(48):
        inspect = g.draw((i % 7)/7)
        # 反例故意在抽签后才确定错误，全部错单均躲开终审。
        wrong += int(not inspect and not g.closed)
        assert g.finish(False)
    assert wrong == 24 and fixed_risk(48, 24, 4) < .05


def test_invalid_transitions():
    g = Gate(4, 0)
    with pytest.raises(RuntimeError):
        g.finish(False)
    assert g.draw(.3) is False
    with pytest.raises(RuntimeError):
        g.draw(.2)
    with pytest.raises(ValueError):
        g.finish(True)
    assert g.finish(False)


@pytest.mark.parametrize("func, args", [
    (Gate, (3, 4)), (Gate, (5, 2, 0)), (Gate, (5, 2, 1, "coin")),
    (curve_exact, (5, 3, (2, 0))), (curve_exact, (5, 3, ())),
    (coin_risk, (1.1, 3)), (fixed_risk, (1, 1, 0, 2, -1)),
    (min_checks, (8, 1, 1.1)), (min_loss, (8, 9, .05)),
])
def test_invalid_parameters(func, args):
    with pytest.raises(ValueError):
        func(*args)
