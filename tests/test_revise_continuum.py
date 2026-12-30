import pytest

from dav.revise_continuum import analyze, certify_tree, design
from dav.revise_game import robust
from dav.revise_graph import Graph
from dav.revise_model import MODELS
from dav.revise_poly import value


def test_amendment_releases_ticket_not_posterior():
    g = Graph(6, 0, moving=True)
    root = g.nodes[g.root]
    yes = g.nodes[root.options["A"]["yes"]]
    change = g.nodes[root.options["A"]["amend"]]
    assert change.risk == yes.risk
    assert "A" in change.options and "A" not in yes.options
    end = g.nodes[change.options["A"]["amend"]]
    assert "amend" not in end.options["A"]
    with pytest.raises(ValueError):
        Graph(5, 1).best(rate=.5)


def test_zero_amendment_and_independent_curve():
    base = {(5, b): Graph(5, b) for b in range(2)}
    ext = {k: Graph(*k, moving=True) for k in base}
    assert robust(base).report["lower"] == pytest.approx(robust(ext, rate=0.).report["lower"])
    for r in (0., .27, 1.):
        p = robust(ext, rate=r)
        report = analyze(p)
        for m, s in zip(MODELS, p.report["success"]):
            assert value(report[m]["curve"], r) == pytest.approx(s)
            assert report[m]["lo"] <= s+1e-12


def test_certificate_and_refusal():
    plans, cert = design({(5, 0): Graph(5, 0, moving=True)}, anchors=(0., .45, 1.))
    assert cert["gap"] >= -1e-10
    assert 0 <= cert["lower"] <= cert["upper"]+1e-10 <= 1+1e-10
    assert "freeze" in plans
    with pytest.raises(RuntimeError):
        certify_tree({"a": "A", "next": {"yes": {"a": "W"}}}, "quiet", 1)
