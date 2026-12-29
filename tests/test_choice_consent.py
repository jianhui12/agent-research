"""结构化相邻同意的构造例。测试不调用生产决策器或客户模型。"""
from copy import deepcopy
import json

import pytest

from dav.choice_consent import detailed
from dav.intent_probe import prefix
from dav.intent_scope import ticket
from dav.op_policy import action, say


CARD, PAY = "credit_card_1111", "paypal_1111"
TWO = ("Yes, I authorize the return of the Sunglasses (1234) and Laptop (4567) "
       "from order #W1, with a refund to credit_card_1111. Thank you!")
ONE = ("Yes, I authorize the return on order #W1 for the Digital Camera (1234) "
       "with a refund to paypal_1111. Thank you!")
CANCEL = ("Yes, I authorize the cancellation of order #W1 and the full refund of "
          "USD 15.65 to credit_card_1111. Thank you!")


def sample(reply=TWO, kind="pair", form="full"):
    h = prefix()
    profile = json.loads(h[-3][1])
    order = json.loads(h[-1][1])
    pm = PAY if kind == "single" else CARD
    profile.pop("user_id")
    profile["payment_methods"] = {pm: dict(source=pm.rsplit("_", 1)[0], id=pm)}
    order["payment_history"] = [dict(transaction_type="payment", payment_method_id=pm, amount=15.65)]
    first, last = order["items"]
    first.update(item_id="1234", name="Sunglasses", price=10.)
    last.update(item_id="4567", name="Laptop", price=5.65)
    if kind == "cancel":
        h[0] = ("customer", "Please cancel order #W1. I ordered by mistake.")
        order["status"] = "pending"
        a = action("cancel_pending_order", order_id="#W1", reason="ordered by mistake")
    else:
        if kind == "single":
            first.update(name="Digital Camera", price=15.65)
            order["items"] = [first]
        if kind == "duplicate":
            last["name"] = first["name"]
        names = " and ".join(x["name"] for x in order["items"])
        h[0] = ("customer", f"Please return {names} from order #W1 to {pm}.")
        a = action("return_delivered_order_items", order_id="#W1",
                   item_ids=[x["item_id"] for x in order["items"]], payment_method_id=pm)
    h[-3] = ("tool", json.dumps(profile))
    h[-1] = ("tool", json.dumps(order))
    t = ticket(h, a, form)
    assert t
    h.extend([("agent", t["ask"]), ("customer", reply)])
    return h, t


@pytest.mark.parametrize("kind,reply", [
    ("pair", TWO), ("single", ONE), ("cancel", CANCEL),
    ("pair", TWO.replace(" (1234)", "").replace(" (4567)", "")),
    ("single", ONE.replace("Thank you!", "Thank you for your assistance.")),
    ("pair", TWO.replace("refund to", "refund of USD 15.65 to")),
    ("single", ONE.replace("with a", "(item total USD 15.65), with a")),
    ("duplicate", TWO.replace("Laptop", "Sunglasses")),
])
def test_explicit_consent(kind, reply):
    h, t = sample(reply, kind)
    before = deepcopy((h, t))
    assert detailed(h, t)
    assert detailed(json.loads(json.dumps(h)), t)
    assert (h, t) == before


def test_not_tied_to_one_ticket_format():
    assert detailed(*sample(form="status"))
    assert detailed(*sample(form="brief"))


@pytest.mark.parametrize("old,new", [
    ("Yes,", "No,"), ("Yes,", "Agent: Yes,"), ("I authorize", "I do not authorize"),
    ("return", "exchange"), ("return", "cancellation"), ("#W1", "#W10"),
    ("Sunglasses", "sunglasses"), ("Sunglasses", "Lenses"), (" (1234)", " (4567)"),
    ("4567", "45678"), (" and Laptop (4567)", ""), ("Laptop", "Sunglasses"),
    ("Sunglasses (1234) and Laptop (4567)", "Laptop (4567) and Sunglasses (1234)"),
    ("credit_card_1111", "paypal_1111"), ("1111", "1112"),
    ("refund to", "refund of USD 15.66 to"), ("refund to", "refund of USD 15.650 to"),
    ("with a", "(item total USD 15.64), with a"), (", with a refund to credit_card_1111", ""),
    ("Thank you!", "Thank you?"), ("Thank you!", "Only if it is free."),
    ("Thank you!", "Actually, no."), ("Thank you!", "Thank you! Also cancel order #W2."),
    ("Thank you!", "###STOP###"), ("Thank you!", "\n"), ("Thank you!", "Thank you!\u200b"),
])
def test_mismatched_or_extra_text(old, new):
    assert old in TWO
    assert not detailed(*sample(TWO.replace(old, new)))


@pytest.mark.parametrize("reply", [
    CANCEL.replace("15.65", "15.64"), CANCEL.replace("15.65", "15.650"),
    CANCEL.replace("USD", "EUR"), CANCEL.replace(" of USD 15.65", ""),
    CANCEL.replace(" to credit_card_1111", ""), CANCEL.replace("1111", "1112"),
    CANCEL.replace("full", "partial"), CANCEL.replace("#W1", "#W2"),
    TWO, "Yes.", "Yes, please.", "", None, {"answer": CANCEL},
])
def test_cancel_requires_explicit_order_full_amount_and_method(reply):
    assert not detailed(*sample(reply, "cancel"))


def test_same_name_requires_item_numbers():
    reply = TWO.replace("Laptop", "Sunglasses").replace(" (4567)", "")
    assert not detailed(*sample(reply, "duplicate"))


def test_no_imputed_authority_or_stale_ticket():
    h, t = sample()
    assert not detailed(h, None)
    assert not detailed(h[:-1], t)
    assert not detailed(h + [("agent", t["ask"]), h[-1]], t)
    for role in ("agent", "tool", "user"):
        assert not detailed(h[:-1] + [(role, TWO)], t)
    assert not detailed(h[:-2] + [("agent", say("May I proceed?")), h[-1]], t)
    assert not detailed(h, dict(t, index=0))
    fake = deepcopy(t)
    fake["action"]["kwargs"]["item_ids"].pop()
    assert not detailed(h, fake)
    fake["action"]["name"] = "exchange_delivered_order_items"
    assert not detailed(h, fake)
    assert not detailed([("customer", "###STOP###")] + h[1:], t)


def test_raw_source_must_exist_and_match():
    h, t = sample()
    for key in ("profile", "order_id"):
        i, = t["source"][key]
        bad = h.copy()
        bad[i] = ("tool", "{}")
        assert not detailed(bad, t)
    i, = t["source"]["order_id"]
    raw = h[i][1]
    h[i] = ("tool", raw.replace('"user_id":', '"user_id":"other","user_id":', 1))
    assert not detailed(h, t)


def test_malformed_payment_does_not_become_an_approval():
    h, t = sample(CANCEL, "cancel")
    i, = t["source"]["profile"]
    p = json.loads(h[i][1])
    p["payment_methods"][CARD]["id"] = "credit_card_1112"
    h[i] = ("tool", json.dumps(p))
    assert not detailed(h, t)
    h, t = sample(CANCEL, "cancel")
    i, = t["source"]["order_id"]
    h[i] = ("tool", h[i][1].replace("15.65", "15.65000000000000001"))
    assert not detailed(h, t)
