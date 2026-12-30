from itertools import product

import pytest

from dav.revise_bench import build, exact, experiment, interval, pair
from dav.revise_game import restricted, robust
from dav.revise_graph import Graph, dot


def test_rock_paper_and_dominated_rules():
    rows = [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (.01, .01, .01)]
    lo, mix, x = restricted(rows)
    assert lo == pytest.approx(1/3) and x == pytest.approx((1/3,)*3)
    assert sorted(i for i, _ in mix) == [0, 1, 2]
    for payoffs in ([(.8, .8, .6)], [(1, 0, 1), (0, 1, 1)], [(0, 0, 0)]*3):
        lo, mix, x = restricted(payoffs)
        assert lo == pytest.approx(max(dot(row, x) for row in payoffs))
        assert sum(w for i, w in mix) == pytest.approx(1)
        assert lo == pytest.approx(min(sum(w*payoffs[i][k] for i, w in mix)
                                      for k in range(3)))


def test_tree_duality_against_enumerated_grid():
    g = Graph(5, 0)
    plan = robust({(5, 0): g})
    rep = plan.report
    grid = [(i/10, j/10, (10-i-j)/10) for i in range(11) for j in range(11-i)]
    assert rep["upper"]-rep["lower"] <= 1e-8
    assert rep["lower"] <= min(dot(q, g.best(q)[0]) for q in grid)+1e-10
    assert rep["lower"] >= max(min(g.best(q)[0]) for q in grid)-1e-10


def test_common_support_and_sample_accounting():
    bank = {(5, b): Graph(5, b) for b in range(2)}
    # 仅在小图上解博弈，正式样本不在单测中使用。
    plans = build(bank)
    assert exact(plans)["ordinary"]["quiet"]["success"] <= .225
    for p in plans.values():
        for _, tables in p.components:
            for h, b in product([7, 9], range(2)):
                tables[h, b] = tables[5, b]
    result, paired = experiment(plans, "base", n=8, seed=137)
    assert all(x["n"] == 48 for x in result["overall"].values())
    assert interval(paired["two"]) == result["paired"]["two"]
    assert pair(1, 0) == {"n": 1, "win": 1, "loss": 0}
    assert interval([{"n": 100, "win": 27, "loss": 17}])["delta"] == .1
