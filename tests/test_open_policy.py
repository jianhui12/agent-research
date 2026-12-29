import json
import pytest
from dav.intent_probe import prefix, GIFT, CARD
from dav.open_policy import make, FIELDS
from dav.op_policy import WRITES
from dav.tx_policy import build


def agent(arm="v37"):
    a = build(arm, [], "", lambda *args: '{"name":"respond","kwargs":{"content":"Details?"}}')
    a.audit_candidates = True
    return a


def cancel():
    h = prefix()
    h[0] = ("customer", "Please cancel #W1.")
    h[-1] = ("tool", json.dumps(dict(json.loads(h[-1][1]),status="pending")))
    return h


def step(a,h,reply=None):
    b = a.run(h, lambda:19.)
    if reply:
        h.extend([("agent",b),("customer",reply)])
    return b


def test_open_is_not_consent():
    a,h = agent(),cancel()
    q = step(a,h,"I ordered by mistake.")
    assert not a.ticket and q["kwargs"]["content"]==FIELDS["reason"]
    b = step(a,h,"Yes.")
    assert b["name"]=="respond" and a.ticket
    assert step(a,h)["name"]=="cancel_pending_order" and not a.ticket
    assert [x["kind"] for x in a.trace if x["kind"] not in ("candidate","space")]==[
        "open_ask","rebuild","disclose","redeem"]


@pytest.mark.parametrize("reply", ["Yes.","No.","###STOP###","Do not proceed."])
def test_no_success_after_empty_intent(reply):
    a,h = agent(),cancel()
    step(a,h,reply)
    assert step(a,h)["name"] not in WRITES and not a.ticket and a.paused


def test_renew():
    a,h = agent(),prefix()
    step(a,h,"Actually use "+GIFT+" instead.")
    assert a.ticket["action"]["kwargs"]["payment_method_id"]==CARD
    assert step(a,h,"Yes.")["name"]=="respond"
    assert a.ticket["action"]["kwargs"]["payment_method_id"]==GIFT
    assert step(a,h)["kwargs"]["payment_method_id"]==GIFT
    assert all(any(e["kind"]==k for e in a.trace) for k in ["invalidated","redisclose","redeem"])


def test_no_renew_and_no_gap():
    for arm in ("freeze37","v37"):
        a,h = agent(arm),prefix()
        step(a,h,"Use "+GIFT+" instead.")
        if arm=="v37":
            h.extend([h[5],h[6]])
        assert step(a,h)["name"] not in WRITES and a.paused and not a.ticket


def test_registration():
    for name in ("v37","one37","passive37","freeze37","fixed37","front37","proto37"):
        assert agent(name)
    with pytest.raises(ValueError):
        make("unknown37", [], "", None)
    a,h = agent("passive37"),cancel()
    assert step(a,h)["name"]=="respond" and not a.asked and not a.ticket
