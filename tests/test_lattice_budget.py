"""以显式整单笛卡尔积和漏答位置枚举作为独立对照。"""
from collections import Counter
from copy import deepcopy
from itertools import combinations, product
from random import Random

import pytest

from dav.lattice_budget import _frontier, design


def _oracle(tables, fields, budget, required):
    baskets = list(product(*tables))
    questions = [(i, j) for i, keys in enumerate(fields) for j in range(len(keys))]
    best = None
    for size in range(min(len(questions), budget) + 1):
        for query in combinations(questions, size):
            if not set(required).issubset(i for i, _ in query):
                continue
            residuals = []
            for skip in (None, *query):
                # 直接逐个整单分组，不使用局部最大组、合并公式或前沿。
                buckets = Counter(tuple(b[i][fields[i][j]] for i, j in query if (i, j) != skip)
                                  for b in baskets)
                residuals.append(max(buckets.values()))
            score = (max(residuals), residuals[0], size, query)
            if best is None or score < best:
                best = score
    if best is None:
        raise ValueError("no feasible query")
    worst, complete, cost, query = best
    selected = [[] for _ in fields]
    for i, j in query:
        selected[i].append(fields[i][j])
    return dict(selected=selected, worst=worst, complete=complete, cost=cost)


def test_matches_exhaustive_whole_basket_oracle():
    rng = Random(11482)
    for _ in range(100):
        n = rng.randint(1, 3)
        fields = [list("zab"[:rng.randint(0, 3)]) for _ in range(n)]
        tables = [[{k: rng.choice(("0", "0", "1", "2")) for k in keys}
                   for _ in range(rng.randint(1, 4))] for keys in fields]
        required = [i for i, keys in enumerate(fields) if keys and rng.randrange(2)]
        budget = rng.randint(len(required), sum(map(len, fields)) + 1)
        before = deepcopy((tables, fields, required))
        expected = _oracle(tables, fields, budget, required)
        assert design(tables, fields, budget, required) == expected
        assert (tables, fields, required) == before


def test_repeated_values_and_two_equivalent_discriminators():
    rows = [dict(z="r", a="x"), dict(z="r", a="x"), dict(z="g", a="y")]
    assert design([rows], [["z", "a"]], 1) == dict(selected=[["z"]], worst=3, complete=2, cost=1)
    assert design([rows], [["z", "a"]], 10) == dict(selected=[["z", "a"]], worst=2, complete=2, cost=2)
    # 额外列不入题。即使全部答对，重复行仍是两个候选。
    assert design([rows], [[]], 10) == dict(selected=[[]], worst=3, complete=3, cost=0)


def test_only_one_omission_across_items_and_early_index_tie():
    rows = [dict(x="0"), dict(x="1")]
    tables, fields = [rows, rows], [["x"], ["x"]]
    assert design(tables, fields, 2) == dict(selected=[["x"], ["x"]], worst=2, complete=1, cost=2)
    assert design(tables, fields, 1) == dict(selected=[["x"], []], worst=4, complete=2, cost=1)
    assert design(tables, fields, 1, (1,)) == dict(selected=[[], ["x"]], worst=4, complete=2, cost=1)
    assert design(tables, fields, 0) == dict(selected=[[], []], worst=4, complete=4, cost=0)


def test_recover_earlier_tie_even_if_weakly_dominated_locally():
    # (a,b) 全答、漏一答为 (1,3)，局部被 (a,c) 的 (1,2) 支配。
    # 当首件 x 自身漏答可剩 3 个候选时，两组的整单得分相同。
    tables = [[dict(x=str(i)) for i in range(3)],
              [dict(zip("abc", row)) for row in ("000", "100", "201", "011")]]
    fields = [["x"], ["a", "b", "c"]]
    expected = dict(selected=[["x"], ["a", "b"]], worst=3, complete=1, cost=3)
    assert _oracle(tables, fields, 3, ()) == expected
    assert design(tables, fields, 3) == expected
    assert _frontier([(1, 3), (1, 2), (1, 2), (2, 2)]) == [(1, 2)]
    assert _frontier([(3, 5), (1, 8), (2, 6), (3, 8), (1, 9)]) == [(1, 8), (2, 6), (3, 5)]


def test_forced_coverage_minimum_cost_and_large_exact_domain():
    tables = [[dict(x="0", y="1")], [dict(x="a"), dict(x="a")]]
    fields = [["y", "x"], ["x"]]
    assert design(tables, fields, 3)["cost"] == 0
    assert design(tables, fields, 3, {0, 1}) == dict(selected=[["y"], ["x"]], worst=2, complete=2, cost=2)
    assert design(tables, fields, 1, [1, 1])["cost"] == 1
    huge = design([[{}, {}, {}] for _ in range(48)], [[] for _ in range(48)], 0)
    assert huge == dict(selected=[[] for _ in range(48)], worst=3**48, complete=3**48, cost=0)


@pytest.mark.parametrize("tables,fields,budget,required", [
    ([], [], 0, ()), ([[]], [[]], 0, ()), ([[{}]], [], 0, ()),
    ([[{}]], [["missing"]], 0, ()), ([[dict(x="1")]], [["x", "x"]], 1, ()),
    ([[dict(x=1)]], [["x"]], 1, ()), ([[{}]], [[{}]], 0, ()),
    ([["bad"]], [[]], 0, ()), ([[{}]], [[]], -1, ()), ([[{}]], [[]], True, ()),
    ([[{}]], [[]], 1.2, ()), ([[{}]], [[]], 1, [True]), ([[{}]], [[]], 1, [-1]),
    ([[{}]], [[]], 1, [1]), ([[{}]], [[]], 1, None), ([[{}]], [[]], 1, [0]),
    ([[dict(x="a")]], [["x"]], 0, [0]),
    ([[dict(x="a")], [dict(y="b")]], [["x"], ["y"]], 1, [0, 1]),
])
def test_invalid_or_uncoverable_inputs(tables, fields, budget, required):
    with pytest.raises(ValueError):
        design(tables, fields, budget, required)
