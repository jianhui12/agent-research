"""逐一生成真实错位与核实应答，独立核对压缩公式和逐步 DP。"""
from functools import lru_cache
from itertools import accumulate, product

import pytest

from dav.recur_blind import miss_profile, path_profile, single, upper_profile
from dav.recur_exact import _Run, minimax


def splits(u, d):
    if d == 1:
        yield (u,)
        return
    for x in range(u + 1):
        for g in splits(u - x, d - 1):
            yield (x,) + g


def traces(n, b, l):
    return [x for x in product((0, 1), repeat=n)
            if sum(x) <= l and sum(v > w for v, w in zip(x, (0,) + x)) <= b]


def oracle(g, xset):
    k = len(g) - 1
    one, two = [0] * (k + 1), [0] * (k + 1)
    for ans in product((0, 1), repeat=k):
        a = _Run(g)
        feed = iter(ans)
        paid = []
        for t in range(a.n):
            bit = next(feed) if a.ask() else None
            a.update(bit)
            if bit is not None:
                paid.append((t, bit))
        assert len(paid) == k
        for x in xset:
            hide = sum(x[t] > z for t, z in paid)
            invent = sum(x[t] < z for t, z in paid)
            miss = sum(x) - sum(x[t] for t, _ in paid)
            if not invent:
                one[hide] = max(one[hide], miss + hide)
            f = hide + invent
            two[f] = max(two[f], miss + f)
    return tuple(accumulate(one, max)), tuple(accumulate(two, max))


@pytest.mark.parametrize("n", range(1, 6))
def test_every_gap_assignment(n):
    for k in range(n + 1):
        for b in range(1, (n + 1) // 2 + 1):
            for l in range(n + 1):
                xset = traces(n, b, l)
                for g in splits(n - k, k + 1):
                    pure, both = oracle(g, xset)
                    assert miss_profile(g, b, l, k) == path_profile(g, b, l, k) == pure
                    assert path_profile(g, b, l, k, "both") == both
                    assert pure[k] == l
                    if g == tuple(sorted(g, reverse=True)):
                        for mode, row in (("blind", pure), ("both", both)):
                            hi = upper_profile(g, b, l, k, mode)
                            assert all(x <= y for x, y in zip(row, hi))


def tree(n, k, l, c):
    # 可依据此前反馈选择任意行动，包括保留预算。独立于间隔正规形。
    @lru_cache(None)
    def visit(t, left, pool):
        if t == n:
            return max(damage for _, _, damage in pool)
        wait = visit(t + 1, left, tuple((x, h, d + x[t]) for x, h, d in pool))
        if not left:
            return wait
        pos = tuple((x, h, d) for x, h, d in pool if x[t])
        neg = tuple((x, h + x[t], d + x[t]) for x, h, d in pool if h + x[t] <= c)
        buy = max(visit(t + 1, left - 1, group) for group in (pos, neg) if group)
        return min(wait, buy)

    answer = visit(0, k, tuple((x, 0, 0) for x in traces(n, 1, l)))
    visit.cache_clear()
    return answer


@pytest.mark.parametrize("n", range(1, 6))
def test_one_interval_decision_tree(n):
    for k in range(n + 1):
        for l in range(n + 1):
            for c in range(k + 1):
                m, g = single(n, k, l, c)
                assert m == tree(n, k, l, c)
                assert m == miss_profile(g, 1, l, c)[-1]
                if not c:
                    assert m == minimax(n, k, 1, l)


def test_contamination_limits():
    assert single(7, 3, 4, 1) == (3, (2, 0, 2, 0))
    assert miss_profile((2, 2, 0, 0), 1, 4, 1)[1] == 4
    assert path_profile((1, 1), 1, 2, 1, "both")[1] == 2
    assert upper_profile((1, 1), 1, 2, 1, "both")[1] == 3
    assert path_profile((1, 1), 1, 1, 1, "both")[1] == 2
    assert path_profile((1, 1), 1, 1, 1, "blind")[1] == 1
    assert path_profile((1, 1), 0, 0, 1, "both")[1] == 1
    with pytest.raises(ValueError):
        upper_profile((0, 2), 1, 1, 1)
    with pytest.raises(ValueError):
        path_profile((1, 1), 1, 1, 2)
    with pytest.raises(ValueError):
        single(5, 1, 2, -1)
