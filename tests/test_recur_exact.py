"""独立枚举二元世界。观测树允许任意反馈依赖决策，不限间隔规则。"""
from functools import lru_cache
from itertools import product

import pytest

from dav.recur_exact import Family, Robust, Schedule, minimax, witness


def worlds(n):
    return [(x, sum(v > y for v, y in zip(x, (0,) + x)), sum(x))
            for x in product((0, 1), repeat=n)]


def tree(n, k, pool):
    # 初始分数可为负。叶子分数为漏核数减去该带针对的比较基准。
    @lru_cache(None)
    def visit(t, left, state):
        if t == n:
            return max(score for _, score in state)
        hold = visit(t + 1, left, tuple((x, score + x[t]) for x, score in state))
        if not left:
            return hold
        children = [tuple((x, score) for x, score in state if x[t] == bit)
                    for bit in (0, 1)]
        pay = max(visit(t + 1, left - 1, z) for z in children if z)
        return min(hold, pay)

    result = visit(0, k, tuple(pool))
    visit.cache_clear()
    return result


def play(rule, tape):
    missed = 0
    for bit in tape:
        buy = rule.ask()
        rule.update(bit if buy else None)
        missed += bit * (not buy)
    assert rule.tick == len(tape) and rule.left == 0
    return missed


@pytest.mark.parametrize("n", range(1, 7))
def test_exact_tree_and_all_masks(n):
    tapes = worlds(n)
    for k in range(n + 1):
        for l in range(1, n + 1):
            for b in range(1, (n + 1) // 2 + 1):
                options = [(x, 0) for x, r, t in tapes if r <= b and t <= l]
                value = tree(n, k, options)
                assert minimax(n, k, b, l) == value
                assert max(play(Schedule(n, k, b, l), x) for x, _ in options) == value
                w = witness(Schedule(n, k, b, l).gaps, b, l)
                assert (w, 0) in options
                assert play(Schedule(n, k, b, l), w) == value


@pytest.mark.parametrize("n", range(1, 7))
def test_unknown_class_tree(n):
    tapes = worlds(n)
    bs = range(1, (n + 1) // 2 + 1)
    families = [[(b, l) for b in bs] for l in range(1, n + 1)]
    families += [[(b, l) for b in bs for l in range(1, n + 1)],
                 [(1, n), (n, max(1, n // 2))]]
    for k in range(n + 1):
        for pairs in families:
            pools = [[(x, 0) for x, r, t in tapes if r <= b and t <= l] for b, l in pairs]
            baseline = [tree(n, k, pool) for pool in pools]
            # 一条带可属于多个类。取最难与之竞争的参照，即最小的先知损失。
            costs = {}
            for v, pool in zip(baseline, pools):
                for x, _ in pool:
                    costs[x] = max(costs.get(x, -n), -v)
            a = Family(n, k, pairs)
            assert a.best == tuple(baseline)
            assert a.regret == tree(n, k, costs.items())
            for (b, l), pool, target in zip(pairs, pools, a.curve):
                assert max(play(Family(n, k, pairs), x) for x, _ in pool) == target
                x = witness(a.gaps, b, l)
                assert (x, 0) in pool and play(Family(n, k, pairs), x) == target


def test_one_run_reduction_and_extremes():
    for n in range(1, 19):
        for l in range(1, n + 1):
            for k in range(n + 1):
                m = next((i for i in range(l) if (n - l) // (i + 1) + l - i <= k), l)
                assert minimax(n, k, 1, l) == m
                assert minimax(n, k, n, l) == min(n - k, l)
                assert minimax(n, k, l, n) == n - k
    assert minimax(168, 84, 1, 56) == 3
    assert minimax(0, 0, 0, 0) == minimax(5, 1, 0, 4) == 0
    assert Robust(4, 2, 3, 0).curve == (0, 0, 0)


def test_predeclared_profile():
    a = Robust(48, 24, 8, 16)
    assert a.best == (2, 4, 6, 8, 10, 10, 11, 11)
    assert a.gaps == (2,) * 5 + (1,) * 14 + (0,) * 6
    assert a.regret == 3 and a.curve == (5, 6, 7, 8, 10, 11, 12, 13)
    for b, v in enumerate(a.curve, 1):
        assert play(Robust(48, 24, 8, 16), witness(a.gaps, b, 16)) == v
    # 超出总量或段数上限后，预算与观测接口仍然成立。
    assert play(a, (1,) * 48) == 24
    play(Robust(48, 24, 8, 16), (0, 1) * 24)


def test_causality():
    a = Robust(48, 24, 8, 16)
    with pytest.raises(ValueError):
        a.update(None)
    assert not a.ask()
    with pytest.raises(ValueError):
        a.ask()
    with pytest.raises(ValueError):
        a.update(False)
    a.update(None)
    assert not a.ask()
    a.update(None)
    assert a.ask()
    with pytest.raises(ValueError):
        a.update(None)
    a.update(True)
    assert a.ask()
    a.update(False)
    assert not a.ask()
    with pytest.raises(ValueError):
        Schedule(1, 2, 1, 1)
    with pytest.raises(ValueError):
        Family(5, 2, ())
