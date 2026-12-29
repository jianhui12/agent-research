from copy import deepcopy
import pytest
from dav.intent_probe import prefix, GIFT
from dav.intent_scope import valid, ticket
from dav.link_policy import reserve
from dav.op_policy import WRITES
from dav.tx_policy import build


def controller(name="v39"):
    a=build(name,[],"",None)
    a.audit_candidates=True
    return a


def step(a,h,reply=None,seconds=15.):
    action=a.run(h,lambda:seconds)
    if reply:
        h.extend([("agent",action),("customer",reply)])
    return action


@pytest.mark.parametrize("name,form",[("v39","dispatch"),("form39","dispatch"),
                                      ("full39","full"),("brief39","brief"),("now39","dispatch")])
def test_timing_comparators(name,form):
    a,h=controller(name),prefix()
    ask=step(a,h,"Yes.")
    t=deepcopy(a.ticket)
    assert t==ticket(h[:-2],t["action"],form) and valid(h,t)
    assert ask==t["ask"]
    b=step(a,h)
    assert b==t["action"] and a.ticket is None
    assert sum(x["kind"]=="redeem" for x in a.trace)==1
    h.extend([("agent",b),("tool","Error: offline")])
    assert step(a,h)["name"] not in WRITES


@pytest.mark.parametrize("reply",["Yes. ###STOP###","No thanks.","Wait, don't submit.",
                                   "Yes, if it costs nothing.","Yes, but use a different card."])
def test_refuse_conditional_or_cancelled(reply):
    a,h=controller(),prefix()
    step(a,h,reply)
    assert step(a,h)["name"] not in WRITES


def test_expired_and_changed():
    a,h=controller(),prefix()
    step(a,h,"Use "+GIFT+" instead.")
    t=deepcopy(a.ticket)
    a2=step(a,h,"Yes.")
    assert a2["name"]=="respond" and not valid(h,t) and valid(h,a.ticket)
    assert step(a,h)["kwargs"]["payment_method_id"]==GIFT
    assert len([e for e in a.trace if e["kind"]=="dispatch"])==1


def test_window_before_after_and_inside():
    assert reserve([0]*31,2.,"ask") and not reserve([0]*33,12.,"ask")
    assert reserve([0]*33,.25,"execute") and not reserve([0]*35,20.,"execute")
    for stage in ["before","after","during"]:
        a,h=controller(),prefix()
        if stage!="before":
            step(a,h,"Yes.")
        remaining=iter([.3,.1] if stage=="during" else [.1])
        assert a.run(h,lambda:next(remaining))["name"] not in WRITES
        assert a.paused and not a.ticket
        assert step(a,h)["name"] not in WRITES
