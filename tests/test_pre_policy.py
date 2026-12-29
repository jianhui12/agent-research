import json
from pathlib import Path
import pytest

from dav.intent_probe import prefix
from dav.intent_scope import valid
from dav.link_audit import catalog_key
from dav.op_policy import WRITES
from dav.pre_policy import choose
from dav.pre_study import study
from dav.tx_policy import build


def cancellation(text="I was wondering if I could cancel order #W1. I no longer need it."):
    h=prefix()
    h[0]=("customer",text)
    h[-1]=("tool",json.dumps(dict(json.loads(h[-1][1]),status="pending")))
    return h


@pytest.mark.parametrize("arm",["v41","freeze41","joint41"])
def test_permission_needs_same_disclosure(arm):
    h=cancellation()
    a=build(arm,[],"",None)
    q=a.run(h,lambda:15.)
    assert a.ticket and a.ticket["form"]==("brief" if arm=="joint41" else "verify")
    assert "#W1" in q["kwargs"]["content"] and "USD 50.00" in q["kwargs"]["content"]
    assert not valid(h+[("agent",q),("customer","Yes, but use a different order.")],a.ticket)
    assert not valid(h+[("agent",q),("customer","Yes. ###STOP###")],a.ticket)
    approved=h+[("agent",q),("customer","Yes.")]
    assert valid(approved,a.ticket)
    assert a.run(approved,lambda:12.)["name"]=="cancel_pending_order"
    assert not a.ticket


@pytest.mark.parametrize("arm",["v41","confirm41","joint41","freeze41"])
def test_stop_and_unresolved_condition(arm):
    a=build(arm,[],"",None)
    h=cancellation("I need to cancel order #W1 by mistake.")
    q=a.run(h,lambda:15.)
    assert a.ticket
    assert a.run(h+[("agent",q),("customer","Yes. ###STOP###")],lambda:12.)["name"] not in WRITES
    assert not a.ticket
    if arm!="confirm41":
        a=build(arm,[],"",None)
        h=cancellation("Cancel order #W1 by mistake only if I get my refund today.")
        q=a.run(h,lambda:15.)
        assert not a.ticket and q["name"] not in WRITES


def test_budget_and_revision_modes():
    h=cancellation()
    assert choose(h,{},5.9,False)=="pending"
    assert choose(h,{},15.,True)=="revised"
    assert choose(h,{},15.,False)=="verify"
    a=build("v41",[],"",None)
    a.run(h,lambda:1.99)
    assert not a.ticket


ROOT=Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(),reason="pinned environment")
def test_reset_and_scoring_are_the_same_task():
    from dav.live_env import environment
    from dav.pre_panel import tasks
    from dav.intent_chain import empty_reward
    panels=study(ROOT,"pre41")
    for i in (0,23):
        r=panels["dev"][i]
        assert catalog_key(r)=="retail/pre41"
        env=environment(r,lambda *args:"hello")
        assert env.task==tasks(ROOT)[i]==env.reset(i).info.task
        assert empty_reward(r)==(0,False)
        with pytest.raises(ValueError):
            environment(dict(r,group="wrong"),None)
