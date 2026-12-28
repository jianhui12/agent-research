import json
import pytest
from dav.intent_probe import prefix, draft, GIFT, CARD
from dav.intent_repair import ids, canonical
from dav.tx_policy import build
from dav.op_policy import WRITES


def agent(name="direct32", raw=101):
    ag = build(name, [], "", None)
    ag.audit_candidates = True
    ag.binder = lambda h: None
    ag.actor = lambda h, left: broken(h, raw)
    return ag


def broken(h, raw):
    a = draft(h)
    a["kwargs"]["item_ids"] = raw
    return a


@pytest.mark.parametrize("raw", [True, 101.0, ["101", None], [], "-101", "101,102", [0, {}]])
def test_reject_unsafe_conversion(raw):
    assert ids(raw) is None


@pytest.mark.parametrize("raw", [101, "101", [101], ["501"]])
def test_repair_still_requires_fresh_yes(raw):
    ag = agent(raw=raw)
    h = prefix()
    ask = ag.run(h, lambda: 12)
    assert ask["name"] == "respond" and ag.ticket
    plans = [x for x in ag.trace if x["kind"] == "candidate" and x["source"] == "plan"]
    assert len(plans) == 1 and plans[0]["action"] == draft(h)
    assert ag.run(h+[("agent", ask), ("customer", "Yes.")], lambda: 8) == draft(h)


def test_no_guess_and_no_disclosure_before_identity():
    h = prefix()
    ag = agent()
    q = ag.run(h[:1], lambda: 10)
    assert "email" in q["kwargs"]["content"] and "#W1" not in str(q)
    assert not ag.ticket
    order = json.loads(h[-1][1])
    order["items"].append(dict(order["items"][0], item_id="103"))
    assert not canonical(h, broken(h, "501"), order)
    assert not canonical(h, broken(h, [101, 101]), order)
    assert not canonical(h+[("customer", "Not the shirt")], broken(h, 101), order)
    assert not canonical(h+[("customer", "On #W2")], broken(h, 101), order)


def test_no_repair_ablation_and_unknown_refund():
    h = prefix()
    a = agent("ask32")
    assert a.run(h, lambda: 2)["name"] == "respond" and not a.ticket
    a = agent()
    b = broken(h, 101)
    b["kwargs"]["payment_method_id"] = "gift_card_unknown"
    assert a.recover(h, b)["name"] not in WRITES and not a.ticket


def test_repair_then_revision():
    a = agent()
    h = prefix()
    first = a.run(h, lambda: 12)
    h += [("agent", first), ("customer", "Actually use "+GIFT+" instead.")]
    second = a.run(h, lambda: 10)
    assert second["name"] == "respond" and GIFT in str(second) and CARD not in str(second)
    assert a.run(h+[("agent", second), ("customer", "Yes. ###STOP###")], lambda: 8)["name"] not in WRITES
