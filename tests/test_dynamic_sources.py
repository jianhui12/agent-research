from pathlib import Path
from runpy import run_path

import pytest

from dav.dynamic_sources import DynamicPlanner, update_score
from dav.recovery_risk import _operation_template
from dav.risk_joint_planner import RiskPlan
from dav.source_reselection import SourcePlanner

build = run_path(str(Path(__file__).parents[1]/"scripts"/"compare_sources.py"))["build"]


@pytest.mark.parametrize("p,sen,spe", [(0, .9, .9), (.2, .9, .8), (.5, .2, .3),
                                      (.1, .4, .6), (1, .9, .9)])
def test_score_matches_bayes_positive_shift(p, sen, spe):
    f = p*sen + (1-p)*(1-spe)
    expected = max(0., p*sen - p*f) + max(0., p*(1-sen) - p*(1-f))
    assert update_score(p, sen, spe, 20) == pytest.approx(20*expected)


def test_global_cap_reuse_and_tie_break(monkeypatch):
    s, c = build(("fork", .12, 8, "none"))
    root = RiskPlan("recover", "D1@v1", 1., 0.)
    d = DynamicPlanner(c)
    d.states = d.replays = 0
    visited = []
    original = d._branches
    def track(state, v):
        visited.append(v)
        return original(state, v)
    monkeypatch.setattr(d, "_branches", track)
    opt, extra = d._evaluate(s, root, [root])
    assert set(opt[1]) == {"D2@v2", "D3@v2"}
    assert extra["sources"] == ("D1@v2", "D2@v2")
    assert visited == list(extra["sources"])
    assert extra["screened"] == "D2@v2"
    assert all(v is None or v in visited for _,v in extra["by_label"])
    child = _operation_template(s, root.version_id, 4096).candidate
    belief = d._belief(child.graph, child.observations)
    assert d._pool(s, child, root, [root], opt[1][::-1], belief)[0] == extra["sources"]
    assert s.current_version_id("D1")=="D1@v1"


def test_when_only_new_output_is_retry_reuse_static_pair():
    s, c = build(("fork", .12, 8, "mixed"))
    plans = [RiskPlan("recover", v, q, 0.) for v,q in (("D3@v1",1.), ("D1@v1",2.))]
    values = []
    for d in (DynamicPlanner(c), SourcePlanner(c)):
        d.replays = d.states = 0
        values.append(d._evaluate(s, plans[0], plans))
    assert values[0] == values[1]


def test_no_budget_no_replay_sources():
    s, c = build(("diamond", .12, 4, "both"))
    d = DynamicPlanner(c)
    d.states = d.replays = 0
    root = RiskPlan("recover", "D0@v1", 1., 0.)
    opt, extra = d._evaluate(s, root, [root])
    assert opt[3:] == (0., 0.) and not extra["sources"]
