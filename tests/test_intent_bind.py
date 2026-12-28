"""合成客户与目录，只检查提出的载荷，不执行交易。"""
import json
import pytest

from dav.intent_bind import bind
from dav.op_policy import action, say


def turns(status, *messages, available=True, balance=12., orders=("#W1",)):
    profile = dict(user_id="u", orders=orders, payment_methods={
        "credit_card_1": dict(source="credit_card", last_four="1111"),
        "credit_card_2": dict(source="credit_card", last_four="2222"),
        "gift_card_1": dict(source="gift_card", balance=balance)})
    item = dict(name="Shirt", item_id="a", price=20., product_id="p",
                options={"color": "red", "size": "medium"})
    order = dict(user_id="u", order_id="#W1", status=status, items=[item],
                 payment_history=[dict(transaction_type="payment", amount=20.,
                                       payment_method_id="credit_card_1")])
    variants = {k: dict(options=dict(color=color, size=size), price=30., available=available)
                for k, color, size in [("b", "blue", "medium"), ("c", "blue", "large"),
                                       ("d", "white", "large")]}
    h = [("customer", messages[0]),
         ("agent", action("find_user_id_by_email", email="a")), ("tool", "u"),
         ("agent", action("get_user_details", user_id="u")), ("tool", json.dumps(profile)),
         ("agent", action("get_order_details", order_id="#W1")), ("tool", json.dumps(order)),
         ("agent", action("get_product_details", product_id="p")),
         ("tool", json.dumps(dict(product_id="p", variants=variants)))]
    for msg in messages[1:]:
        h += [("agent", say("Which details?")), ("customer", msg)]
    return h


def test_multiturn_cancel_identity_and_repetition():
    h = turns("pending", "Please cancel my order.", "I ordered by mistake.")
    a = action("cancel_pending_order", order_id="#W1", reason="ordered by mistake")
    assert bind(h) == a
    assert bind(h[:1] + h[3:]) is None
    assert bind(h + [("agent", a), ("tool", "{}")]) is None
    assert bind(h + [("agent", say("Confirm?")), ("customer", "yes ###STOP###")]) is None
    assert bind(turns("pending", "Cancel #W1", "No longer needed"))["kwargs"]["reason"] == "no longer needed"


@pytest.mark.parametrize("msg", ["#W2", "Wait", "Don't cancel", "Also return the shirt",
                                "unless it's shipped", "no longer needed or by mistake"])
def test_refuse_mixed_and_ambiguous(msg):
    assert bind(turns("pending", "Cancel #W1 by mistake", msg)) is None


def test_account_unique_or_explicit():
    assert bind(turns("pending", "Cancel by mistake", orders=("#W1", "#W2"))) is None
    assert bind(turns("pending", "Cancel #W1 by mistake", orders=("#W1", "#W2")))
    assert bind(turns("pending", "Cancel #W1 by mistake", orders=("#W2",))) is None
    assert bind(turns("delivered", "Cancel #W1 by mistake")) is None


def test_return_corrected_destination_and_wrong_card():
    h = turns("delivered", "I want to return the shirt.", "Original payment.",
              "Actually use gift_card_1 instead.")
    assert bind(h) == action("return_delivered_order_items", order_id="#W1",
                             item_ids=["a"], payment_method_id="gift_card_1")
    assert bind(turns("delivered", "Return shirt", "card ending in 2222")) is None
    assert bind(turns("delivered", "Return shirt", "Original payment", "gift_card_1")) is None
    assert bind(turns("delivered", "Return shirt", "Original payment", "Actually use a different card")) is None


def test_payment_requires_distinct_known_and_funded():
    assert bind(turns("pending", "Change my payment method", "card ending in 2222")) == action(
        "modify_pending_order_payment", order_id="#W1", payment_method_id="credit_card_2")
    for msg in ("original payment method", "gift card", "credit card", "gift_card_999"):
        assert bind(turns("pending", "Change my payment method", msg)) is None
    assert bind(turns("pending", "Switch payment", "gift card", balance=20.))


def test_variants_require_unique_available_affordable_match():
    request = ["Exchange the shirt", "blue", "large", "gift card"]
    h = turns("delivered", *request)
    a = action("exchange_delivered_order_items", order_id="#W1", item_ids=["a"],
               new_item_ids=["c"], payment_method_id="gift_card_1")
    assert bind(h) == a
    assert bind(turns("delivered", *request, "Actually white instead"))["kwargs"]["new_item_ids"] == ["d"]
    assert bind(turns("delivered", *request, "Actually purple instead")) is None
    assert bind(turns("delivered", *request, available=False)) is None
    assert bind(turns("delivered", *request, balance=9.99)) is None
    assert bind(turns("delivered", "Exchange the shirt", "blue", "gift card")) is None
    assert bind(turns("pending", "Modify the shirt", "blue large", "original payment"))["name"] == "modify_pending_order_items"
