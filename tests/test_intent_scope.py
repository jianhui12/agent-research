"""Synthetic transitions only. A positive reply is bound to the exact proposal."""
from copy import deepcopy
import json
import pytest

from dav.intent_scope import ticket, valid, disclosure, diff
from dav.op_policy import action, say


def fixture():
    profile = dict(user_id="u", orders=["#W1", "#W2"], payment_methods={
        "card": {"source": "credit_card"}, "gift_card_222": {"source": "gift_card", "balance": 120}})
    order = dict(user_id="u", order_id="#W1", status="delivered",
                 payment_history=[dict(payment_method_id="card", transaction_type="payment", amount=32)],
                 items=[dict(name="Shirt", item_id="x", product_id="p", price=12),
                        dict(name="Trousers", item_id="y", product_id="q", price=20)])
    h = [("customer", "Return the shirt on #W1 to my card"),
         ("agent", action("find_user_id_by_email", email="fake")), ("tool", "u"),
         ("agent", action("get_user_details", user_id="u")), ("tool", json.dumps(profile)),
         ("agent", action("get_order_details", order_id="#W1")), ("tool", json.dumps(order))]
    a = action("return_delivered_order_items", order_id="#W1", item_ids=["x"], payment_method_id="card")
    return h, a, order


def answer(h, t, s="yes"):
    return h + [("agent", t["ask"]), ("customer", s)]


def test_round_trip_replay_mismatch_and_one_shot():
    h, a, _ = fixture()
    t = json.loads(json.dumps(ticket(h, a)))
    assert t["ask"] == disclosure(h, a)
    assert t["source"]["items"] == [6]
    assert all(x in t["ask"]["kwargs"]["content"] for x in ("#W1", "Shirt", "12.00", "card"))
    assert valid(answer(h, t), t) and valid(json.loads(json.dumps(answer(h, t))), t)
    assert not valid(answer(answer(h, t), t), t)
    a["kwargs"]["item_ids"].append("y")
    assert t["action"]["kwargs"]["item_ids"] == ["x"]
    tampered = deepcopy(t)
    tampered["action"] = a
    assert not valid(answer(h, t), tampered)
    assert not valid(h + [("agent", say("OK?")), ("customer", "yes")], t)


@pytest.mark.parametrize("text", ["Yes ###STOP###", "yes but add trousers", "no",
                                  "yes if free", "yes, instead use gift_card_222", "sure", ""])
def test_deny_more_than_assent(text):
    h, a, _ = fixture()
    t = ticket(h, a)
    assert not valid(answer(h, t, text), t)


def test_only_affected_fields_and_new_permission():
    h, a, _ = fixture()
    t = ticket(h, a)
    revised = answer(h, t, "Yes, but use gift_card_222")
    a["kwargs"]["payment_method_id"] = "gift_card_222"
    new = ticket(revised, a)
    delta = diff(t, new)
    assert "payment" in delta and "intent" in delta and "items" not in delta and "amount" not in delta
    assert "gift_card_222" in new["ask"]["kwargs"]["content"]
    assert not valid(revised, t) and not valid(revised, new)
    assert valid(answer(revised, new), new)
    a["kwargs"]["item_ids"].append("y")
    expanded = ticket(revised, a)
    assert {"items", "amount", "item_ids"} <= set(diff(new, expanded))
    assert not valid(answer(revised, new), expanded)


def test_conflicting_or_unrelated_evidence():
    h, a, order = fixture()
    t = ticket(h, a)
    unrelated = h + [("agent", say("Anything else?")), ("customer", "I also need #W2")]
    assert diff(t, ticket(unrelated, a)) == []
    assert not valid(answer(unrelated, t), t)
    order["items"][0]["price"] = 14
    h[-1] = ("tool", json.dumps(order))
    assert "amount" in diff(t, ticket(h, a))
    assert not valid(answer(h, t), t)
    order["user_id"] = "other"
    h[-1] = ("tool", json.dumps(order))
    assert ticket(h, a) is None


def test_catalog_repricing_and_payment_limit():
    h, _, _ = fixture()
    a = action("exchange_delivered_order_items", order_id="#W1", item_ids=["x"],
               new_item_ids=["z"], payment_method_id="gift_card_222")
    assert ticket(h, a) is None
    v = dict(options={"color": "blue"}, price=17, available=True)
    cat = dict(product_id="p", variants={"z": v})
    h += [("agent", action("get_product_details", product_id="p")), ("tool", json.dumps(cat))]
    t = ticket(h, a)
    assert all(s in t["ask"]["kwargs"]["content"] for s in ("blue", "5.00", "z", "gift_card_222"))
    v["price"] = 8
    h[-1] = ("tool", json.dumps(cat))
    new = ticket(h, a)
    assert "refund USD 4.00" in new["ask"]["kwargs"]["content"]
    assert "variants" in diff(t, new) and not valid(answer(h, t), t)
    v["price"] = 999
    h[-1] = ("tool", json.dumps(cat))
    assert ticket(h, a) is None


def test_cancel_payment_and_stale_order():
    h, _, order = fixture()
    order["status"] = "pending"
    h[-1] = ("tool", json.dumps(order))
    a = action("cancel_pending_order", order_id="#W1", reason="no longer needed")
    assert "refund USD 32.00 to card" in disclosure(h, a)["kwargs"]["content"]
    pay = action("modify_pending_order_payment", order_id="#W1", payment_method_id="gift_card_222")
    assert ticket(h, pay) and valid(answer(h, ticket(h, pay)), ticket(h, pay))
    order["status"] = "cancelled"
    h += [("agent", a), ("tool", json.dumps(order))]
    assert ticket(h, a) is None and ticket(h, pay) is None
