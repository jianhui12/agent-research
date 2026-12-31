"""独立展开混合检验，精确核对方向分歧的可达性及重复重启支出。"""
from fractions import Fraction
from itertools import product
from math import prod

import pytest

from dav.crest_watch import Gap, Watch, sufficient, tail


@pytest.mark.parametrize("epoch", [1, 2, 3, 8, 16, 127])
def test_exact_first_streak_and_renewal(epoch):
    g = Gap(epoch)
    budget = Fraction(1, 100 * epoch * (epoch + 1))
    first = Fraction(1, 2**g.first)
    assert first <= budget < 2 * first
    spent = first
    for i in range(1, 201):
        assert not g.add(True, True, False)
        alloc = (budget - first) / (i * (i + 1))
        size = Fraction(1, 2**g.limit)
        assert size <= alloc < 2 * size
        spent += size
        assert spent < budget
    for _ in range(g.limit - 1):
        assert not g.add(1, 0, 1)
        assert not g.add(0, 0, 1)
        assert not g.add(1, 1, 1)
    assert g.add(1, 0, 1)
    assert g.add(1, 1, 0)


def test_risk_alarm_before_attribution_and_latched():
    w = Watch()
    assert not w.add(1, 0, 1)
    assert w.add(1, 0, 1)
    assert w.risk and not w.gap
    for _ in range(6):
        assert w.add(1, 0, 1)
    assert w.gap and w.risk
    assert w.add(0, 0, 0)


def test_direction_only_and_missing_gold():
    g, w = Gap(), Watch()
    for i in range(2000):
        assert not g.add(1, i % 2, 1 - i % 2)
        assert not w.add(0, 0, 1)
    with pytest.raises(ValueError):
        w.add(None, 0, 0)
    assert w.n == 2000


@pytest.mark.parametrize("epoch", [0, -1, 1.5, True])
def test_epoch(epoch):
    with pytest.raises(ValueError):
        Watch(epoch)


def test_expand_risk():
    for seq in product((0, 1), repeat=8):
        w = Watch()
        for n, x in enumerate(seq, 1):
            w.add(x, 0, 0)
            direct = tail(n)
            for s in range(n):
                for q in (.1, .3):
                    direct += .5 * (tail(s) - tail(s + 1)) * prod(
                        q / .005 if b else (1 - q) / .995 for b in seq[s:n])
            assert w.score == pytest.approx(direct)
            if w.risk:
                break


@pytest.mark.parametrize("start", [1, 4, 129, 500])
@pytest.mark.parametrize("length", [1, 4, 16, 64, 192])
def test_late_bound(start, length):
    m = sufficient(start, length)
    w = .5 * (tail(start - 1) - tail(start))
    def best(j):
        return w * max((q / .005)**j * ((1 - q) / .995)**(length - j)
                       for q in (.1, .30))
    if m <= length:
        assert best(m) >= 50
        watch = Watch()
        for x in [0] * (start - 1 + length - m) + [1] * m:
            watch.add(x, x, 1)
        assert watch.risk
    assert best(m - 1) < 50


def test_infinite_epoch_spending():
    a = sum(Fraction(1, Watch(j).threshold) + Fraction(1, Gap(j).denom)
            for j in range(1, 1000))
    assert a == Fraction(999, 20000)


def test_stopped_risk_mass():
    # 状态完全枚举至第十次抽查，独立核对可选停止后的总质量。
    total = false = 0.
    for seq in product((0, 1), repeat=10):
        w = Watch()
        for x in seq:
            w.add(x, x, 1)
        p = .005**sum(seq) * .995**(10 - sum(seq))
        total += p * w.score
        false += p * w.risk
    assert total == pytest.approx(1.)
    assert false <= .02
