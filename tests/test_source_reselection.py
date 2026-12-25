from runpy import run_path
from pathlib import Path

import pytest

from dav.joint_actions import recovery_candidates
from dav.joint_planner import JointPlanner
from dav.joint_recheck import RecheckPlanner
from dav.recovery_risk import _operation_template
from dav.risk_joint_planner import RiskPlan
from dav.source_reselection import SourcePlanner, shortlist

study = run_path(str(Path(__file__).parents[1]/"scripts"/"compare_sources.py"))
build = study["build"]


def setup_state():
    s, c = build(("fork", .12, 8, "mixed"))
    plans = [RiskPlan("recover", f"D{j}@v1", q, 0.)
             for j, q in [(3, 1), (1, 2), (0, 3), (2, 4)]]
    op = _operation_template(s, plans[0].version_id, 4096)
    return s, c, plans, op


def test_screening_remaps_source_to_live_version():
    s, _, plans, op = setup_state()
    pair = shortlist(s, op.candidate, plans[0], plans[::-1], "pair")
    assert pair == ("D3@v2", "D1@v1")
    assert set(shortlist(s, op.candidate, plans[0], plans, "all")) == set(
        recovery_candidates(op.candidate))
    assert s.current_version_id("D3") == "D3@v1"


def test_no_checks_matches_child_oracle():
    s, c, plans, op = setup_state()
    # Remove other feasible checks by supplying observations before the recovery.
    s.record_verification("D0@v1", "pass")
    op = _operation_template(s, plans[0].version_id, 4096)
    assert op.candidate.budgets.verification_remaining == 0
    planner = SourcePlanner(c, mode="all")
    planner.states = planner.replays = 0
    option, extra = planner._evaluate(s, plans[0], plans)
    oracle = JointPlanner(c, verification_depth=1, recovery_depth=1).decide(op.candidate)
    assert option[3]+option[4] == pytest.approx(op.p_commit * (oracle.baseline_cost-oracle.expected_total))
    assert option[2] is None and not extra["by_label"]


def test_conditional_reselection_has_nested_values_and_no_mutation():
    s, c, plans, op = setup_state()
    before = s.checkpoint()
    same = RecheckPlanner(c)
    same.states = same.replays = 0
    gains = [sum(same._option(s, plans[0].version_id)[3:])]
    for mode in ("pair", "all"):
        planner = SourcePlanner(c, mode=mode)
        planner.states = planner.replays = 0
        opt, extra = planner._evaluate(s, plans[0], plans)
        gains.append(sum(opt[3:]))
        assert all(a is None or a in extra["sources"] for _, a in extra["by_label"])
        assert len(extra["sources"]) == (2 if mode=="pair" else 4)
        assert opt[1] == ("D3@v2",)
    assert gains[0] <= gains[1]+1e-8 and gains[1] <= gains[2]+1e-8
    assert gains[2] > gains[0]+1e-8
    ref = JointPlanner(c, verification_depth=1, recovery_depth=2)
    ref.states = ref.replays = 0
    child = op.candidate
    loss = ref._loss(child, ref._belief(child.graph, child.observations))
    values = study["values"](ref, s, child, plans[0].version_id)
    assert gains[2] == pytest.approx(op.p_commit * (loss - values["free_new"]))
    assert s.checkpoint() == before


def test_no_retry_budget_and_invalid_mode():
    s, c = build(("diamond", .12, 4, "fail"))
    p = SourcePlanner(c)
    p.states = p.replays = 0
    root = RiskPlan("recover", "D0@v1", 1., 0.)
    option, extra = p._evaluate(s, root, [root])
    assert option[3:] == (0., 0.) and not extra["sources"]
    with pytest.raises(ValueError):
        SourcePlanner(c, mode="unknown")
