"""公开前缀的价值选择、失效、过期、许可语义与硬约束。"""
from copy import deepcopy
import json
import math
import pytest

from dav.choice_value import choose
from dav.intent_probe import prefix
from dav.intent_scope import valid, ticket
from dav.op_policy import WRITES
from dav.tx_policy import build


def q(groups, kind="field", fields=1):
    return dict(groups=groups,kind=kind,fields=fields)


@pytest.mark.parametrize("slots,seconds,expected", [
    (2,10,"pause"), (3,1.9,"pause"), (3,9,"fast"), (4,7,"fast"),
    (8,12,"offer"), (7,2.9,"fast")])
def test_hard_window_and_soft_value(slots,seconds,expected):
    d=choose(1,[],slots,seconds,ready=True)
    assert d["action"]==expected and math.isfinite(d["score"])
    if expected=="fast":
        assert d["baseline"]=="offer" and d["altered"]


def test_crossed_queries_require_suffix_budget():
    queries=[q([0,0,1,1]),q([0,1,0,1]),q([0,1,2,3],"joint",2)]
    assert choose(4,queries,4,12)["action"]=="joint"
    assert choose(4,queries,4,12,regime="fixed44")["action"]=="field"
    assert choose(4,queries[:2],4,12)["action"]=="pause"
    assert choose(4,queries[:2],6,12)["action"]=="field"
    assert choose(4,queries,3,12)["action"]=="pause"


def test_unknown_must_not_be_treated_as_consent_or_ready():
    for n in (0,1,2):
        assert choose(n,[],8,10)["action"]=="pause"
    assert choose(0,[q([])],5,10)["action"]=="field"
    # 仅剩三槽时没有重签余量。高修订风险下普通披露的匹配收益更大。
    d=choose(1,[q([0])],3,10,tentative=True)
    assert d["action"]=="offer"
    u=.53*1.25
    assert d["score"]==round(.79*((1-u)*.925-.18*u)-.009,6)
    assert choose(1,[q([0])],6,10,tentative=True)["action"]=="field"
    with pytest.raises(ValueError):
        choose(2,[],8,10,ready=True)
    with pytest.raises(ValueError):
        choose(2,[q([1])],5,10)


def test_risk_makes_a_preference_check_valuable():
    queries=[q([0],"check")]
    assert choose(1,queries,8,13,ready=True)["action"]=="offer"
    assert choose(1,queries,8,13,ready=True,uncertain=True)["action"]=="check"
    assert choose(1,queries,3,13,ready=True,uncertain=True)["action"]=="fast"
    assert choose(1,[],4,8,revise=True,ready=True)["action"]=="renew"


@pytest.mark.parametrize("arm",["v44","freeze44","fixed44","blind44"])
def test_pause_trace_under_deadline(arm):
    d=choose(1,[],2,5,ready=True,regime=arm)
    assert d["action"]=="pause" and d["score"]==0 and d["values"]=={"pause/-1":0}


@pytest.mark.parametrize("arm",["fixed44","blind44","v44","freeze44"])
@pytest.mark.parametrize("answer,approved",[
    ("Yes.",True),("Yes, please submit the return.",True),("Thanks",False),
    ("Yes, please cancel the order.",False),("Yes, if it is free.",False),
    ("Yes. ###STOP###",False),("No.",False)])
def test_only_exact_current_grant(arm,answer,approved):
    h=prefix()
    p=build(arm,[],"",None)
    p.audit_candidates=True
    msg=p.run(h,lambda:16.)
    t=deepcopy(p.ticket)
    assert t and t==ticket(h,t["action"],t["form"])
    h.extend([("agent",msg),("customer",answer)])
    assert valid(h,t)==approved
    assert not valid(h+[("agent",msg),("customer",answer)],t)
    assert (p.run(h,lambda:12.)["name"] in WRITES)==approved


def test_deadline_does_not_allow_dispatch_without_receipt():
    h=prefix()
    p=build("v44",[],"",None)
    p.limit=len(h)//2+3
    ask=p.run(h,lambda:10.)
    assert p.ticket["form"]=="choice_fast"
    h.extend([("agent",ask),("customer","Yes.")])
    assert p.run(h,lambda:.1)["name"] not in WRITES and not p.ticket


@pytest.mark.parametrize("arm",["v44","freeze44","fixed44","blind44"])
def test_revision_requires_new_approval(arm):
    h=prefix()
    h[0]=("customer","Cancel order #W1 by mistake.")
    h[-1]=("tool",json.dumps(dict(json.loads(h[-1][1]),status="pending")))
    p=build(arm,[],"",None)
    p.audit_candidates=True
    ask=p.run(h,lambda:15.)
    first=p.ticket
    h.extend([("agent",ask),("customer","Actually the reason is that I no longer need it.")])
    again=p.run(h,lambda:10.)
    assert again["name"] not in WRITES and not valid(h,first)
    if arm=="freeze44":
        assert not p.ticket and p.paused
    else:
        assert p.ticket and p.ticket["scope"]!=first["scope"]
        assert p.ticket["form"]=="choice_revised"
        h.extend([("agent",again),("customer","Yes.")])
        assert not valid(h,first)
        assert p.run(h,lambda:8.)["kwargs"]["reason"]=="no longer needed"
