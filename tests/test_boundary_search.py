from pathlib import Path
from runpy import run_path

import pytest

from dav.adaptive_paths import PathPlanner
from dav.boundary_search import BoundaryPlanner, _guard, _pairs
from dav.joint_actions import verify_successors, recovery_candidates
from dav.joint_planner import JointPlanner
from dav.recovery_risk import _operation_template
from dav.objective import TaskTarget


build = run_path(str(Path(__file__).parents[1]/"scripts"/"compare_sources.py"))["build"]


@pytest.mark.parametrize("rule", ["fixed", "near", "safe"])
def test_rival_recovers_missing_fork_action(rule):
    s, c = build(("fork", .30, 4, "both"))
    old = PathPlanner(c).decide(s)
    p = BoundaryPlanner(c, rule=rule)
    d = p.decide(s)
    assert old.action_kind == "recover" and old.paths["verify"] == "D0@v1"
    assert d.action_kind == "verify" and d.version_id == "D1@v1"
    assert d.paths == old.paths and d.boundary["expanded"]
    assert d.expected_total == pytest.approx(22.489835275355784)
    assert d.boundary["options"][1][3] == [
        ("pass", "D2@v1", "D3@v1"), ("fail", "D0@v1", None)]
    assert not p.menus and s.budgets.verification_remaining == 1
    assert len(s.observations) == 2 and not s.recovery_results


def test_leaf_pair_matches_conditional_physical_branches_and_executes():
    s, c = build(("fork", .30, 4, "both"))
    p = BoundaryPlanner(c)
    _, child, _ = next(t for t in verify_successors(
        s, "D1@v1", p._belief(s.graph, s.observations)) if t[2] == "pass")
    d = p.decide(child)
    assert d.boundary["tail"] == ["D2@v1", "D3@v1"]
    assert d.version_id == "D2@v1"
    ref = JointPlanner(c, verification_depth=0, recovery_depth=2)
    ref.states = ref.replays = 0
    values = []
    for mass, g, o in ref._branches(child, "D2@v1"):
        for prob, end, f in ref._branches(g, "D3@v1"):
            loss = ref._loss(end, ref._belief(end.graph, end.observations))
            values.append((mass*prob, loss+c.lambda_r*(o.recovery_spent+f.recovery_spent)))
    assert len(values) == 4
    assert d.expected_total == pytest.approx(ref._mean(values))
    assert d.expected_total == pytest.approx(19.9666574)


@pytest.mark.parametrize("budget,count", [(1, 0), (2, 1)])
def test_pairs_must_fit_and_not_change_other_outputs(budget, count):
    s, c = build(("fork", .30, budget, "both"))
    ops = {u: _operation_template(s, u, 4096) for u in recovery_candidates(s)}
    assert len(list(_pairs(s, c.targets, ops))) == count
    extra = (TaskTarget("D1", 20, 30),)
    assert len(list(_pairs(s, tuple(c.targets) + extra, ops))) == count


def test_risk_veto_needs_excess_relative_exposure_and_bounded_gap():
    def veto(q=5.5, stop=7., wr=1.5, wv=.6):
        return _guard(5., q, stop, wr, wv, 1., .5, 1e-12)
    assert veto()
    assert not any((veto(5.), veto(5.51), veto(stop=5.5), veto(wr=1.), veto(wv=1.5)))


def test_original_only_and_tail_controls():
    s, c = build(("fork", .30, 4, "both"))
    assert BoundaryPlanner(c, rule="tail").decide(s) == PathPlanner(c).decide(s)
    a = BoundaryPlanner(c, rule="single").decide(s)
    assert not a.boundary["expanded"] and a.version_id == "D0@v1"
    with pytest.raises(ValueError):
        BoundaryPlanner(c, rule="other")
