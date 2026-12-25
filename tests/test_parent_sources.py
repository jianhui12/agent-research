from pathlib import Path
from runpy import run_path
import pytest

from dav.parent_sources import ParentPlanner, fail_shift
from dav.risk_joint_planner import RiskPlan

build = run_path(str(Path(__file__).parents[1]/"scripts"/"compare_sources.py"))["build"]


def test_single_edge_matches_direct_conditioning():
    p, k, intrinsic = .25, .75, .12
    q = 1-(1-intrinsic)*(1-p*k)
    cond = 1-(1-intrinsic)*(1-k)
    assert fail_shift(p,q,k,.9,.9) == pytest.approx(p*(.1+.8*cond)/(.1+.8*q)-p)
    assert fail_shift(p,q,0,.9,.9) == 0
    assert fail_shift(p,q,k,.5,.5) == 0
    assert fail_shift(1,1,1,1,1) == 0


@pytest.mark.parametrize("budget,expected", [(8, "D1@v2"), (5, "D2@v2")])
def test_respect_descendant_cost_and_two_tree_cap(budget, expected):
    s,c = build(("fork", .12, budget, "fail"))
    d = ParentPlanner(c)
    d.states = d.replays = 0
    r = RiskPlan("recover", "D0@v1", 1., 0.)
    _, e = d._evaluate(s,r,[r])
    assert len(e["sources"])<=2
    assert e["screened"]=="D2@v2"
    assert e["sources"][-1]==expected
