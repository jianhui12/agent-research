from pathlib import Path
from runpy import run_path

import pytest

from dav.cross_source import CrossPlanner, _alarms, _alarm_test, _scope, _undo
from dav.exact_belief import ExactBelief
from dav.joint_actions import recover_successors
from dav.retry_preservation import _failed

study = run_path(str(Path(__file__).parents[1]/"scripts"/"score_cross.py"))
build = study["build"]
CASE = (False, "none", .97, .90, 6)


def committed(s, v):
    return next(t for _,t,o,_ in recover_successors(s,v) if o.transaction_status=="committed")


@pytest.mark.parametrize("case", [CASE, (True,"fail",.80,.75,4), (True,"pass",.97,.90,6)])
def test_four_generations_and_leave_one_out(case):
    row = study["evaluate"](case)
    assert row["error"] < 1e-10
    assert all(max(r["residual"]) < 1e-8 for r in row["results"])


def test_anchor_survives_change_of_source_and_new_loss_disjoint():
    s, c = build(CASE)
    mid = committed(s, "B@v2")
    end = committed(mid, "A@v2")
    p = CrossPlanner(c)
    p.states = 0
    assert _alarms(s) == {"B@v2"} and not _alarms(mid)
    assert not _failed(s, "B@v2")
    assert end.current_version_id("B") == "B@v4"
    r, f = _undo(p, s, mid, end, ExactBelief(end.graph, end.observations))
    assert min(r,f) > 0.
    assert (r,f) == pytest.approx(study["endpoint"](s, mid, end, c)[1:])
    assert _undo(p, s, mid, mid, ExactBelief(mid.graph, mid.observations))[1] == 0.


def test_joint_false_alarm_not_independent_and_cap_only_for_wide_actions():
    s,_ = build((True,"fail",.97,.75,6))
    b = ExactBelief(s.graph, s.observations)
    hit = _alarms(s)
    assert hit == {"B@v2", "C@v2"}
    tr = _alarm_test(s,b,hit,_scope(s,"A@v2"),1.)
    assert tr["all_false"] != pytest.approx((1-b.marginal("B@v2"))*(1-b.marginal("C@v2")))
    assert not tr["veto"]
    assert _alarm_test(s,b,hit,_scope(s,"A@v2"),2/tr["all_false"])["veto"]
    assert not _alarm_test(s,b,hit,{"B@v2"},2/tr["all_false"])["veto"]


@pytest.mark.parametrize("rule", ["single","narrow","horizon","protect","signal"])
def test_one_action_execution_contract_and_no_budget_leak(rule):
    s,c = build((False,"none",.97,.90,4))
    obs = s.observations
    d = CrossPlanner(c, rule=rule).decide(s)
    assert d.cross["failed"] == ["B@v2"] and d.method == "cross_"+rule
    assert s.budgets.recovery_remaining == 4 and s.observations == obs
    rows = d.cross["options"]
    assert {x["source"] for x in rows} == {None,"A@v2","B@v2"}
    chosen = next(x for x in rows if x["source"] == d.version_id)
    assert not chosen.get("veto") and d.expected_total == chosen["q"]
    for x in rows[1:]:
        assert x["q"] <= x["single_q"]+1e-8 or rule in ("signal","protect")
        if rule == "single":
            assert x["q"] == pytest.approx(x["single_q"])
        for a in x["branches"]:
            if a["status"] == "rolled_back":
                assert a["second"] != x["source"]
            if rule == "narrow":
                assert a["width"] < 2
            assert a["first_fee"] + a["spent"] <= 4+1e-10
