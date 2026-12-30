from itertools import product

import pytest

from dav.revise_envelope import FAMILIES, GUARDS, intercept
from dav.revise_eval import evaluate
from dav.revise_graph import EVENTS, Graph
from dav.revise_model import advance, kernel, mismatch, prior


def test_public_adaptive_degradation_is_bounded_pathwise():
    # 对全部短路径，劣化程度由公开历史和步数确定。核对每次可能的批准和写入。
    def visit(family, z, worst, n, tag):
        assert mismatch(z) <= mismatch(worst)+1e-12
        if not n:
            return
        theta = ((n*3+tag) % 11)/10
        for a, es in EVENTS.items():
            for j, e in enumerate(es):
                x = advance(z, (family, theta), a, e)
                y = advance(worst, (family, 1.), a, e)
                if sum(x):
                    visit(family, x, y, n-1, tag*7+j+ord(a))
    for family, band in product(FAMILIES, (0, 1)):
        z = prior(family, band)
        visit(family, z, z, 4, 0)


def test_hidden_dependent_verifier_can_violate_threshold():
    uniform = .1*.46*.58/(.9*.46+.1*.46*.58)
    conditional = .1*.93*.58/(.9*.46+.1*.93*.58)
    assert uniform < .10 < conditional


def test_endpoint_and_constrained_graph():
    for k in range(4):
        assert kernel(("quiet", 1.), "V", k, 0) == pytest.approx(kernel("fault", "V", k, 0))
    g = Graph(6, 1, extra_guards=GUARDS)
    unguarded, t = g.best()
    guarded, u = g.best(models=tuple(range(7)))
    assert sum(unguarded) >= sum(guarded)-1e-12
    for model, tree in product(GUARDS, (intercept(t, 1, 6), u)):
        d = evaluate(tree, model, 1, 6)
        assert d["max_write"] <= .10+1e-12
        assert d["max_approval"] <= .20+1e-12
    with pytest.raises(ValueError):
        prior(("quiet", 1.1), 0)
