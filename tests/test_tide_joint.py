"""直接枚举联合样本数，用独立的前后缀缺口公式核验两个优化器。"""
from itertools import product
from math import log
from random import Random

import pytest

from dav.tide_joint import allocate, bottleneck, examples, need, timed


def brute(h, g, u, end, a, b, c):
    best = float("inf")
    for counts in product(*(range(2 * k + 1) for k in u)):
        z = [k / 2 for k in counts]
        old = max([0] + [v - sum(a[j] * z[j] for j in range(i + 1))
                         for i, v in enumerate(h)])
        live = 0
        for i in range(len(g) - 1, -1, -1):
            if end[i]:
                gap = worst = 0
            gap += g[i] - b[i] * z[i]
            worst = max(worst, gap)
            if not i or end[i - 1]:
                live += worst
        best = min(best, old + live + sum(x * y for x, y in zip(c, z)))
    return best


def feasible(plan, h, g, u, end, a, b, c):
    x, y, z = (plan[k] for k in ("historical", "private", "shared"))
    assert min(x + y + z) >= 0
    hist = 0
    for i in range(len(h)):
        assert z[i] <= u[i]
        hist += x[i] + a[i] * z[i]
        assert hist >= h[i]
    for i in range(len(g) - 1, -1, -1):
        if end[i]:
            excess = 0
        excess += y[i] + b[i] * z[i] - g[i]
        assert excess >= 0
    assert plan["cost"] == pytest.approx(sum(x) + sum(y) + sum(p * q for p, q in zip(z, c)))
    assert plan["cost"] == pytest.approx(brute(h, g, u, end, a, b, c))


def test_events():
    assert need(1., .05, 0., .2) == pytest.approx(log(20) / log(1.25))
    assert need(.8, .05, .08, .075) is None
    assert examples()["overlap"] is None
    with pytest.raises(ValueError):
        need(.5, .6, .1, .2)


def test_deadline_and_efficiency():
    d = allocate([4, 5], [5, 5], [4, 4], cost=[1.5, 1])
    assert d["shared"] == [4, 1]
    assert d["saved"] == 3
    p = allocate([1, 3], [1, 4], [2, 8], old=[1, .5], live=[.5, 1])
    assert p["shared"] == [1, 4]
    assert p["cost"] == 5.5


def test_reassignment_and_age():
    d = examples()
    assert d["reroute"]["shared"] == [1, 0, 1]
    assert d["reroute"]["cost"] == 2.4
    assert d["stale"]["cost"] == 2.2
    assert d["limited"] == {"cost": 3., "extra": 1., "deadline": 3}
    assert d["ignores_age"]["cost"] == 2.
    assert timed([0, 1], [1, 0], [0, 1])["cost"] == 1
    assert timed([0, 1], [1, 0], [0, 1], [True, True])["cost"] == 2


@pytest.mark.parametrize("seed", range(16))
def test_enumerated_prices(seed):
    rnd = Random(seed)
    for _ in range(4):
        h = sorted(rnd.choices(range(6), k=3))
        g = rnd.choices(range(4), k=3)
        u = rnd.choices(range(4), k=3)
        a = rnd.choices([.5, 1], k=3)
        b = rnd.choices([.5, 1], k=3)
        c = [rnd.choice([max(x, y), 1, 1.25, 2.25]) for x, y in zip(a, b)]
        end = rnd.choices([True, False], k=2) + [True]
        feasible(allocate(h, g, u, a, b, c), h, g, u, [True] * 3, a, b, c)
        feasible(timed(h, g, u, end, a, c), h, g, u, end, a, a, c)
        assert timed(h, g, u, end)["cost"] == bottleneck(h, g, u, end)["cost"]


def test_binary_exhaustion():
    for bits in product((0, 1), repeat=9):
        h = [sum(bits[:i]) for i in (1, 2, 3)]
        g, u = bits[3:6], bits[6:]
        for end in ([False, False, True], [True, True, True]):
            d = timed(h, g, u, end)
            assert all(k.is_integer() for k in d["shared"])
            assert bottleneck(h, g, u, end)["cost"] == d["cost"]
            if end[0]:
                assert allocate(h, g, u)["cost"] == d["cost"]


def test_no_information():
    assert timed([1], [2], [4], share=0.)["cost"] == 3
    assert allocate([1], [2], [4], live=0.)["cost"] == 3


@pytest.mark.parametrize("call", [
    lambda: allocate([], [], []),
    lambda: allocate([2, 1], [1, 1], [1, 1]),
    lambda: allocate([1], [1], [-1]),
    lambda: allocate([1], [1], [1], old=1.2),
    lambda: timed([1], [1], [1], [False]),
    lambda: timed([1], [1], [1], cost=.99),
    lambda: timed([1], [], [1]),
])
def test_reject(call):
    with pytest.raises(ValueError):
        call()
