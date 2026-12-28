import pytest
from dav.intent_probe import prefix, draft, GIFT
from dav.intent_scope import ticket, valid
from dav.tx_policy import build


def agent(arm):
    a = build(arm, [], "", None)
    a.actor = lambda h, left: draft(h)
    return a


def test_same_scope_different_wording_not_interchangeable():
    h = prefix()
    t, b = ticket(h, draft(h)), ticket(h, draft(h), "brief")
    assert t["scope"] == b["scope"] and t["action"] == b["action"] and t["ask"] != b["ask"]
    assert all(x in str(b["ask"]) for x in ("#W1","Shirt","20.00","credit_card_1111"))
    r = h+[("agent",b["ask"]),("customer","Yes.")]
    assert valid(r,b) and not valid(r,t) and not valid(r,dict(b,form="full"))
    assert not valid(r[:-1]+[("customer","Yes. ###STOP###")], b)
    assert not ticket(h, draft(h), "other")


@pytest.mark.parametrize("name", ["v33","long33","broad33","direct33"])
def test_two_questions_controlled(name):
    h = prefix()
    a = agent(name)
    msg = a.run(h, lambda: 10)
    assert msg["name"] == "respond"
    if name == "broad33":
        assert a.ticket is None and a.trace[-1]["kind"] == "scope_ask"
    else:
        assert a.ticket and ("form" in a.ticket) == (name != "long33")
    h[0] = ("customer", "I want to return several items on #W1.")
    a = agent(name)
    a.run(h, lambda: 10)
    assert (a.trace[-1]["kind"] == "scope_ask") == (name != "direct33")


def test_brief_renewal():
    a = agent("v33")
    h = prefix()
    q = a.run(h, lambda: 10)
    h += [("agent", q), ("customer", "Actually use "+GIFT+" instead.")]
    second = a.run(h, lambda: 8)
    assert GIFT in str(second) and a.trace[-1]["kind"] == "redisclose"
    assert a.ticket["form"] == "brief"
    assert a.run(h+[("agent", second), ("customer","Yes.")], lambda: 5)["kwargs"]["payment_method_id"] == GIFT
