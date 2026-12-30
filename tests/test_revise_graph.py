import pytest

from dav.revise_eval import evaluate
from dav.revise_graph import CAP, EVENTS, Graph, choose, dot, observe
from dav.revise_model import MODELS, LIMIT, advance, prior


def brute(b, rows, ticket, w):
    # 逐条历史展开，独立检查动作和风险；不使用图键、压缩或策略提取。
    def feasible(x, bound):
        return all(sum(u[2:]) <= bound*sum(u) for u in x)
    values = [0.]
    if ticket and b >= 2 and feasible(rows, LIMIT):
        values.append(sum(p*sum(r[:2]) for p, r in zip(w, rows)))
    for a in "VPA":
        if b < (3 if a == "A" else 4) or (a == "A" and ticket):
            continue
        subtotal = 0.
        allowed = True
        for e in EVENTS[a]:
            r = [advance(row, m, a, e) for m, row in zip(MODELS, rows)]
            if e == "yes" and not feasible(r, LIMIT if b < 5 else CAP):
                allowed = False
                break
            if any(map(sum, r)):
                subtotal += brute(b-1, r, e == "yes", w)
        if allowed:
            values.append(subtotal)
    return max(values)


@pytest.mark.parametrize("budget", [4, 5, 6])
@pytest.mark.parametrize("band", [0, 1])
def test_value_against_uncompressed_recursion(budget, band):
    graph = Graph(budget, band)
    for w in ((.2, .3, .5), (1., 0., 0.)):
        values, tree = graph.best(w)
        target = brute(budget, [prior(m, band) for m in MODELS], False, w)
        assert dot(values, w) == pytest.approx(target, abs=1e-11)
        for v, m in zip(values, MODELS):
            x = evaluate(tree, m, band, budget)
            assert x["success"] == pytest.approx(v)
            assert x["max_write"] <= LIMIT+1e-10
            assert x["max_approval"] <= CAP+1e-10
    if budget == 6:
        assert len(graph.nodes) < graph.strings[graph.root]


def test_write_rechecks_actual_stamp():
    view = dict(done=False, values=(1,)*6, left=4, ticket=False, written=False, version=1)
    tree = {"a": "A", "next": {"yes": {"a": "W"}}}
    leaf, stamp = observe(tree, view, "A", "yes")
    now = dict(view, left=3, ticket=True)
    assert choose(leaf, now, stamp) == "W"
    for delta in (dict(ticket=False), dict(values=(2,)*6), dict(version=2), dict(left=2)):
        assert choose(leaf, dict(now, **delta), stamp) == "S"
    assert observe(tree, now, "P", "same")[1] is None


def test_action_subset_inclusion():
    g = Graph(7, 1)
    v, _ = g.best()
    for opts in ({"actions": "PA"}, {"max_v": 1}, {"pause": False}, {"frozen": True}):
        assert sum(g.best(**opts)[0]) <= sum(v)+1e-12
