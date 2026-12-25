from pathlib import Path
from runpy import run_path

import pytest

from dav.joint_actions import recover_successors
from dav.recovery_order import OrderPlanner
from dav.recovery_risk import _operation_template
from dav.retry_preservation import RetryPlanner, _choose, _failed, _loss_at_risk

study = run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))
build = study["build"]
CASE = (True, True, "pass", .97, .90)


@pytest.mark.parametrize("case", [CASE, (False,False,"none",.8,.55),
                                  (True,False,"fail",.8,.90), (False,True,"fail",.97,.90)])
def test_exact_triples_and_replay_correlation(case):
    result = study["evaluate"](case)
    for a in result["candidates"].values():
        q, damage, undo = a["estimate"]
        assert 0 < undo < damage and q > 0
        assert a["estimate"] == pytest.approx(a["exact"])


def test_committed_source_not_passive_replay_or_stale_evidence():
    before, s, _ = build(CASE)
    assert s.committed_batch("A@v2")["B@v1"] == "B@v2"
    assert not s.committed_batch("B@v2")
    assert _failed(s,"A@v2") == {"B@v2"}
    assert not before.recovery_predecessors()
    untested = next(n for _,n,o,_ in recover_successors(before,"A@v1")
                    if o.transaction_status=="committed")
    assert not _failed(untested,"A@v2")
    child = next(n for _,n,o,_ in recover_successors(s,"B@v2")
                 if o.transaction_status=="committed")
    assert not _failed(child,"A@v2")
    assert child.recovery_predecessors()["B@v3"]=="B@v2"
    assert "B@v3" not in s.recovery_predecessors()


def test_discarded_versions_are_not_corrections():
    before,s,c = build(CASE)
    partial = next(n for _,n,o,_ in recover_successors(before,"A@v1")
                   if o.transaction_status=="rolled_back" and o.discarded_replacements)
    assert not partial.committed_batch("A@v2") and not partial.recovery_predecessors()
    rolled = next(n for _,n,o,_ in recover_successors(s,"A@v2")
                  if o.transaction_status=="rolled_back" and o.recovery_spent==1)
    op = _operation_template(rolled,"A@v2",4096)
    assert op.p_commit==0 and op.spent>0
    assert _loss_at_risk(RetryPlanner(c),rolled,op)==[]
    assert rolled.recovery_predecessors()==s.recovery_predecessors()


def test_local_is_narrower_and_operationally_no_more_expensive():
    _,s,c = build((False, True, "none", .97, .90))
    old = OrderPlanner(c).decide(s)
    assert old.version_id=="A@v2"
    local = RetryPlanner(c,mode="local").decide(s)
    assert local.version_id=="B@v2"
    full,stop,part = local.retry["options"]
    assert full["source"]=="A@v2" and part["width"]<full["width"]
    assert part["spent"] <= full["spent"]
    assert part["rollback_spend"] <= full["rollback_spend"]
    assert stop["q"]==old.baseline_cost
    assert RetryPlanner(c,mode="stop").decide(s).version_id is None
    for mode in ("total","damage","preserve"):
        d = RetryPlanner(c, mode=mode).decide(s)
        winner = min(d.retry["options"],key=lambda x:x["score"])
        assert d.version_id==winner["source"]
        assert d.expected_total==winner["q"]
        assert d.expected_total==pytest.approx(d.baseline_cost-winner["gain"])


def test_proposed_action_wins_tie_and_unknown_mode_rejected():
    opts = [dict(score=q) for q in (1.,2.,1.)]
    assert _choose(opts,"preserve",1e-10) is opts[0]
    assert _choose(opts,"local",1e-10) is opts[2]
    _,_,c = build(CASE)
    with pytest.raises(ValueError):
        RetryPlanner(c,mode="bad")
