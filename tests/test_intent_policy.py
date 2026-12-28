from dav.intent_policy import make, opportunity
from dav.intent_probe import prefix, draft, GIFT, CARD
from dav.intent_bind import bind
from dav.op_policy import WRITES


def test_selective_renewal_does_not_carry_consent():
    h = prefix()
    ag = make("direct31", [], "", None)
    ag.actor = lambda hist, left: draft(hist)
    left = lambda: 11.
    one = ag.run(h, left)
    assert one["name"] == "respond" and CARD in one["kwargs"]["content"]
    h += [("agent", one), ("customer", "Yes, but use "+GIFT+" instead.")]
    two = ag.run(h, left)
    assert two["name"] == "respond" and GIFT in two["kwargs"]["content"]
    assert ag.trace[-1]["kind"] == "redisclose" and "payment" in ag.trace[-1]["changed"]
    assert "items" not in ag.trace[-1]["changed"]
    h += [("agent", two), ("customer", "Yes.")]
    assert ag.run(h, left)["kwargs"]["payment_method_id"] == GIFT


def test_scope_reply_not_approval_and_never_after_stop():
    h = prefix()
    ag = make("v31", [], "", None)
    ag.actor = lambda hist, left: draft(hist)
    first = ag.run(h, lambda: 9)
    assert ag.trace[-1]["kind"] == "scope_ask" and ag.ticket is None
    h += [("agent", first), ("customer", "Yes.")]
    second = ag.run(h, lambda: 7)
    assert second["name"] == "respond" and ag.ticket
    h += [("agent", second), ("customer", "Yes. ###STOP###")]
    assert ag.run(h, lambda: 6)["name"] not in WRITES


def test_only_two_explicit_named_items():
    h = prefix()
    ask = {"name": "respond", "kwargs": {"content": "Confirm scope"}}
    t = h + [("agent", ask), ("customer", "Please return both the shirt and pants on #W1.")]
    assert bind(t)["kwargs"]["item_ids"] == ["101", "102"]
    assert bind(h+[("agent",ask), ("customer","I also have pants.")]) is None


def test_insufficient_slack_and_explicit_complete():
    h = prefix()
    def margin(t):
        return opportunity(h, "#W1", "return_delivered_order_items", t)["margin"]
    assert margin(6.49) < 0 < margin(6.5)
    h[0] = ("customer", "Only return the shirt.")
    assert margin(9) < 0
