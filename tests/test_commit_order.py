from fractions import Fraction as F
from itertools import product

import pytest

from dav.commit_order import interchange, late
from dav.commit_plan import words


def tree(w, p, a, s, seen=False):
    """进入时全是隐藏错配。依次展开退出、更正、继续三支，返回成功、错批、错写。"""
    if not w:
        return F(0), F(int(seen)), F(0)
    first = w[0]
    loss, change = p if first == "P" else a
    keep = 1-loss-change
    if w == "A":
        tail = (F(0), F(1), F(1))
    else:
        tail = tree(w[1:], p, a, s, seen or first == "A")
    return (change*s + keep*tail[0], (loss+change)*seen + keep*tail[1], keep*tail[2])


def test_exact_exchange_including_zero_survival():
    # APP 与 PAP 都接 A，给足每次更正后的重签预算。
    grid = [(F(i, 6), F(j, 6)) for i in range(7) for j in range(7-i)]
    for p, a, s in product(grid, grid, (F(0), F(1, 2), F(1))):
        after = tree("PAPA", p, a, s)
        before = tree("APPA", p, a, s)
        assert after[2] == before[2]
        assert interchange(p, a, s) == (after[0]-before[0], before[1]-after[1])
    with pytest.raises(ValueError):
        interchange((0, 0), (1, .1), .3)


def test_sort_all_legal_short_words():
    p, a = (F(1, 10), F(3, 5)), (F(2, 25), F(1, 5))
    s = F(23, 25)
    assert interchange(p, a, s) == (F(161, 6250), F(63, 125))
    assert interchange(a, p, s)[0] < 0
    for b in range(3, 9):
        for w in words(b):
            z = late(w)
            assert z in words(b) and late(z) == z
            assert sorted(w) == sorted(z) and w.endswith("A") == z.endswith("A")
            x, y = tree(w, p, a, s), tree(z, p, a, s)
            assert y[0] >= x[0] and y[1] <= x[1] and y[2] == x[2]
