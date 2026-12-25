from pathlib import Path
from runpy import run_path

import pytest

from dav.boundary_search import BoundaryPlanner
from dav.recovery_order import OrderPlanner
from dav.risk_joint_planner import RiskPlan

# compare_sources is a sibling script, not an installed module.
@pytest.fixture
def cases(monkeypatch):
    root = Path(__file__).parents[1]/"scripts"
    monkeypatch.syspath_prepend(str(root))
    return run_path(str(root/"score_order.py"))


def test_fixed_orders_agree_with_physical_cost(cases):
    s, c = cases["chain"](.60, 3, False)
    leaf = OrderPlanner(c, variant="leaf").decide(s)
    up = OrderPlanner(c, variant="up").decide(s)
    assert leaf.boundary["tail"] == ["C@v1", "A@v1"]
    assert up.boundary["tail"] == ["A@v1", "C@v1"]
    assert leaf.expected_total == pytest.approx(up.expected_total)
    p = OrderPlanner(c)
    p.states = p.replays = 0
    for u, v in (leaf.boundary["tail"], up.boundary["tail"]):
        terms = []
        for mass, g, o in p._branches(s, u):
            for prob, end, f in p._branches(g, v):
                loss = p._loss(end, p._belief(end.graph,end.observations))
                terms.append((mass*prob, loss+c.lambda_r*(o.recovery_spent+f.recovery_spent)))
        assert p._mean(terms) == pytest.approx(up.expected_total)


@pytest.mark.parametrize("mode", ["tail","leaf","up"])
def test_complete_spend_is_required(cases, mode):
    s, c = cases["chain"](.60, 2, False)
    d = OrderPlanner(c, variant=mode).decide(s)
    assert d.boundary["tail"] == ["B@v1","C@v1"]
    assert not d.boundary["order"]["improved"]


def test_guard_excludes_broad_alternative(cases):
    s, c = cases["chain"](.60, 4, True)
    old = BoundaryPlanner(c).decide(s)
    safe = OrderPlanner(c).decide(s)
    full = OrderPlanner(c, variant="joint").decide(s)
    assert safe.boundary["order"]["cover"] is None
    assert safe.expected_total == old.expected_total
    assert full.boundary["order"]["width"] == 2
    assert full.expected_total < old.expected_total


def test_conditional_plan_does_not_retry_failed_operation(cases):
    s, c = cases["chain"](.60, 4, False)
    p = OrderPlanner(c)
    p.states = p.replays = 0
    _, rows = p._conditional(s,"B@v1",("B@v1","A@v1"))
    bad = next(r for r in rows if r["status"]=="rolled_back")
    assert bad["second"] is None
    assert bad["events"] == [("recompute","B@v1","failed")]
    assert sum(r["mass"] for r in rows)==pytest.approx(1.)
    assert not s.recovery_results and s.budgets.recovery_remaining == 4


def test_old_and_new_version_of_covered_target_are_distinct(cases):
    s,c = cases["chain"](.60, 4, False)
    p = OrderPlanner(c)
    p.states = p.replays = 0
    _, rows = p._conditional(s,"A@v1",("A@v1","B@v1"))
    assert all(r["second"]!="B@v1" for r in rows if r["status"]=="committed")
    assert any(r["second"]=="B@v1" for r in rows if r["status"]=="rolled_back")
    assert p.decide(s).boundary["order"]["branches"]


def test_same_pricing_on_label_and_executed_state(cases):
    s,c = cases["chain"](.60, 4, False)
    p = OrderPlanner(c)
    t = cases["DAVState"](s.graph, cases["BudgetManager"](1,4), recovery_semantics="transactional")
    p.states = p.replays = 0
    from dav.recovery_risk import _operation_template
    from dav.joint_actions import recovery_candidates
    ops = {v:_operation_template(t,v,4096) for v in recovery_candidates(t)}
    loss = p._loss(s,p._belief(s.graph,s.observations))
    menu = {a.version_id:a for a in p._recoveries(s,ops.values())}
    menu[None] = RiskPlan("stop", None, loss, 0.)
    q = menu["B@v1"].expected_total+menu["C@v1"].expected_total-loss
    value, u, _, _ = p._sequence(t,ops,menu,(q,"B@v1","C@v1"),("B@v1","fail"))
    d = p.decide(s)
    assert d.expected_total == pytest.approx(value) and d.version_id == u
    assert not t.observations and not t.recovery_results


def test_no_extra_upstream_for_common_parent(cases):
    s,c = cases["build"](("fork",.30,4,"both"))
    d = OrderPlanner(c).decide(s)
    assert d.version_id=="D1@v1" and d.expected_total == pytest.approx(22.489835275)
    with pytest.raises(ValueError):
        OrderPlanner(c,variant="unknown")
