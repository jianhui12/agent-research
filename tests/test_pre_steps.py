import json
from pathlib import Path
import pytest
from dav.intent_probe import prefix
from dav.op_policy import WRITES
from dav.pre_next import study
from dav.tx_policy import build


def cancel(n):
    h=prefix()
    h[0]=("customer","I want to cancel order #W1.")
    o=json.loads(h[-1][1])
    o["status"]="pending"
    o["items"]=o["items"][:n]
    h[-1]=("tool",json.dumps(o))
    return h


@pytest.mark.parametrize("n,expected",[(1,True),(2,False)])
@pytest.mark.parametrize("arm",["v42","bind42"])
def test_single_item_reason(n,expected,arm):
    h=cancel(n)
    a=build(arm,[],"",None)
    q=a.run(h,lambda:14.)
    assert not a.ticket and "reason" in q["kwargs"]["content"]
    h.extend([("agent",q),("customer","I no longer need the item.")])
    q=a.run(h,lambda:12.)
    assert bool(a.ticket)==expected
    if expected:
        assert a.ticket["form"]==("status" if arm=="v42" else "verify")
        assert a.ticket["action"]["kwargs"]["reason"]=="no longer needed"
        h.extend([("agent",q),("customer","Yes. ###STOP###")])
        assert a.run(h,lambda:9.)["name"] not in WRITES and not a.ticket


def test_steps_and_revisions():
    h=cancel(1)
    h[0]=("customer","I want to cancel order #W1 by mistake.")
    a=build("v42",[],"",None)
    q=a.run(h,lambda:14.)
    assert a.ticket["form"]=="status" and "pending" in q["kwargs"]["content"]
    h.extend([("agent",q),("customer","Actually, I no longer need it.")])
    q=a.run(h,lambda:12.)
    assert a.ticket["form"]=="revised" and a.ticket["action"]["kwargs"]["reason"]=="no longer needed"
    h.extend([("agent",q),("customer","Yes.")])
    assert a.run(h,lambda:8.)["name"]=="cancel_pending_order"


ROOT=Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(),reason="pinned environment")
def test_third_panel_tasks():
    from dav.live_env import environment
    from dav.pre_next import tasks,summary
    p=study(ROOT,"pre42")
    assert len(p["dev"])==summary(ROOT)["n"]==16
    for r,t in zip(p["dev"],tasks(ROOT)):
        assert environment(r,None).task==t
