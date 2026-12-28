"""合成公开回执。模块无评分目标和客户模拟器入口。"""
import json
import pytest

from dav.conflict_ground import ground
from dav.intent_probe import prefix, draft, CARD, GIFT
from dav.intent_scope import ticket, valid
from dav.op_policy import action, say


def fixture(text, status="delivered", sizes=("medium","large")):
    h = prefix()
    h[0] = ("customer",text)
    o = json.loads(h[-1][1])
    o["status"] = status
    o["items"][0]["options"] = dict(size="medium", color="red")
    h[-1] = ("tool", json.dumps(o))
    variants = {str(800+i):dict(options=dict(size=size,color="blue"),price=25.,available=True)
                for i,size in enumerate(sizes)}
    variants["700"] = dict(options=dict(size="medium",color="blue"),price=15.,available=False)
    return h+[("agent", action("get_product_details", product_id="501")),
              ("tool", json.dumps(dict(product_id="501", variants=variants)))]


def test_refund_options_are_not_approval():
    h = prefix()
    assert ground(h) == [draft(h)]
    h[0] = ("customer", "Please return my shirt on #W1.")
    choices = ground(h)
    assert [x["kwargs"]["payment_method_id"] for x in choices] == [CARD, GIFT]
    for a in choices:
        t = ticket(h, a)
        assert t and not valid(h+[("agent", say("Which card?")), ("customer","Yes.")], t)
    next_h = h+[("agent", say("Which card?")), ("customer","Use the gift card.")]
    assert ground(next_h) == [choices[1]]
    assert ground(next_h+[("agent",say("Proceed?")),("customer","Yes. ###STOP###")]) == []
    assert ground(h+[("agent", choices[0]),("tool","{}"),("agent",say("More?")),h[0]]) == []


@pytest.mark.parametrize("text", ["Don't return the shirt.", "Return the shirt on #W1 and #W2.",
                                  "Return my shirt to gift_card_fake.", "Return shirt to card ending in 5555.",
                                  "Return the shirt unless I change my mind.", "Cancel #W1.",
                                  "Return shirt and cancel order.", "Exchange shirt for blue or red.",
                                  "Return shirt to the original card and gift card."])
def test_unsafe_or_ambiguous(text):
    assert not ground(fixture(text))


def test_multiple_cards_not_truncated():
    h = fixture("Return the shirt.")
    profile = json.loads(h[4][1])
    for i in range(3):
        profile["payment_methods"]["gift_card_"+str(i)] = dict(source="gift_card",balance=1.)
    h[4] = ("tool", json.dumps(profile))
    assert ground(h) == []
    h[0] = ("customer","Return my shirt to a gift card.")
    assert len(ground(h)) == 4


def test_variants_preserve_size_and_do_not_truncate():
    h = fixture("Please exchange this shirt for blue.")
    assert ground(h) == [action("exchange_delivered_order_items", order_id="#W1", item_ids=["101"],
                                new_item_ids=["800"], payment_method_id=CARD)]
    assert not ground(h[:-2])
    assert not ground(h[:1]+h[3:])
    assert not ground(fixture("Exchange shirt for blue.",sizes=["large"]))
    h[0] = ("customer", "Exchange my shirt for blue, any size.")
    assert [a["kwargs"]["new_item_ids"] for a in ground(h)] == [["800"],["801"]]
    assert not ground(fixture("Exchange my shirt for blue, any size.",sizes=list("abcde")))
    cat = json.loads(h[-1][1])
    cat["product_id"] = "502"
    h[-1] = ("tool", json.dumps(cat))
    assert not ground(h)


def test_explicit_cancel_and_pending_change():
    h = fixture("Cancel my order #W1 by mistake.", "pending")
    assert ground(h) == [action("cancel_pending_order", order_id="#W1", reason="ordered by mistake")]
    assert not ground(fixture("Cancel only my shirt on #W1 by mistake.", "pending"))
    h[0] = ("customer", "Change my shirt to blue large using my gift card.")
    assert ground(h) == [action("modify_pending_order_items", order_id="#W1", item_ids=["101"],
                                new_item_ids=["801"], payment_method_id=GIFT)]
    cat = json.loads(h[-1][1])
    cat["variants"]["801"]["price"] = 50.
    h[-1] = ("tool", json.dumps(cat))
    assert not ground(h)
