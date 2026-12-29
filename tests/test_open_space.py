"""公开合成前缀，只验证候选空间和票据约束。"""
from copy import deepcopy
import json
import pytest

from dav.intent_probe import CARD, GIFT, draft, prefix
from dav.intent_scope import ticket, valid
from dav.open_space import build_space
from dav.op_policy import action, say


def fixture(text="Exchange my red shirt on #W1 for blue.", status="delivered"):
    h = prefix()
    h[0] = ("customer",text)
    order = json.loads(h[-1][1])
    order["status"] = status
    order["items"][0]["options"] = dict(color="red",size="medium")
    h[-1] = ("tool",json.dumps(order))
    variants = {sku:dict(options=dict(color=color,size=size),price=price,available=stock)
                for sku,color,size,price,stock in [
                    ("101","red","medium",20.,True),("201","blue","medium",24.,True),
                    ("202","green","medium",25.,True),("203","blue","large",50.,True),
                    ("204","yellow","medium",17.,False)]}
    return h+[("agent",action("get_product_details",product_id="501")),
              ("tool",json.dumps(dict(product_id="501",variants=variants)))]


def test_link_no_echo_and_read_minimum():
    h = fixture()
    profile = json.loads(h[4][1])
    del profile["user_id"]
    h[4] = ("tool",json.dumps(profile))
    orig = deepcopy(h)
    for i in [3,5,7]:
        s = build_space(h[:i])
        assert not s["choices"] and s["read"]==h[i][1]
    s = build_space(h)
    assert s["missing"] is None and s["oid"]=="#W1" and not s["read"]
    assert s["choices"] == [action("exchange_delivered_order_items",order_id="#W1",
                                  item_ids=["101"],new_item_ids=["201"],payment_method_id=CARD)]
    assert h==orig
    assert not build_space(h[:1]+h[3:])["choices"]


def test_edit_reopens_catalog_and_changes_money_only_after_renewal():
    h = fixture()
    a, = build_space(h)["choices"]
    t = ticket(h,a)
    changed = h+[("agent",t["ask"]),("customer","Actually make that green and use "+GIFT+" instead.")]
    assert not valid(changed,t)
    b, = build_space(changed,a)["choices"]
    assert b["kwargs"]==dict(order_id="#W1",item_ids=["101"],new_item_ids=["202"],payment_method_id=GIFT)
    t2 = ticket(changed,b)
    assert t2 and t2["scope"]["amount"]!=t["scope"]["amount"]
    assert not valid(changed,t2)
    approved = changed+[("agent",t2["ask"]),("customer","Yes.")]
    assert valid(approved,t2) and not valid(approved,t)


def test_rebuild_preserves_payment_when_only_colour_changes():
    h = fixture("Change my red shirt to blue using my gift card.","pending")
    a, = build_space(h)["choices"]
    assert a["name"]=="modify_pending_order_items" and a["kwargs"]["payment_method_id"]==GIFT
    changed = h+[("agent",ticket(h,a)["ask"]),("customer","Green instead.")]
    b, = build_space(changed,a)["choices"]
    assert b["kwargs"]==dict(a["kwargs"],new_item_ids=["202"])


@pytest.mark.parametrize("reply",["Yellow instead.","Actually purple.","Wait.","###STOP###",
                                   "For my other order.","No.","Do not proceed."])
def test_no_stale_proposal(reply):
    h = fixture()
    a, = build_space(h)["choices"]
    assert not build_space(h+[("agent",ticket(h,a)["ask"]),("customer",reply)],a)["choices"]


def test_variant_then_payment_gap():
    h = fixture("Exchange my shirt, use a different card.")
    assert build_space(h)["missing"]=="variant"
    h += [("agent",say("Which variant?")),("customer","Blue, size large.")]
    assert build_space(h)["missing"]=="payment"
    h += [("agent",say("Which payment?")),("customer",GIFT)]
    assert not build_space(h)["choices"]  # 余额不足，不能擅自改回原卡
    h += [("agent",say("Which payment?")),("customer",CARD)]
    a, = build_space(h)["choices"]
    assert a["kwargs"]["new_item_ids"]==["203"]


def test_candidates_require_clarification():
    h = fixture("Please exchange my shirt for blue, any size.")
    s = build_space(h)
    assert s["missing"]=="variant"
    assert [a["kwargs"]["new_item_ids"] for a in s["choices"]]==[["201"],["203"]]
    assert all(ticket(h,a) for a in s["choices"])
    assert not build_space(h+[("agent",s["choices"][0]),("tool","{}")])["choices"]


def test_disambiguation_after_early_conflict():
    h = fixture("Return or exchange my shirt?")
    assert build_space(h)["missing"]=="operation"
    h += [("agent",say("What should I do?")),("customer","Exchange for blue or green.")]
    assert build_space(h)["missing"]=="variant"
    h += [("agent",say("Which colour?")),("customer","Green.")]
    a, = build_space(h)["choices"]
    assert a["kwargs"]["new_item_ids"]==["202"]


def test_refund_and_cancel_reason():
    h = prefix()
    assert build_space(h)["choices"]==[draft(h)]
    h = fixture("Cancel #W1.","pending")
    assert build_space(h)["missing"]=="reason"
    h += [("agent",say("Why?")),("customer","I ordered by mistake.")]
    a, = build_space(h)["choices"]
    assert a==action("cancel_pending_order",order_id="#W1",reason="ordered by mistake")
    h += [("agent",ticket(h,a)["ask"]),("customer","Actually, no longer needed.")]
    assert build_space(h,a)["choices"][0]["kwargs"]["reason"]=="no longer needed"
    assert not build_space(fixture("Cancel only my shirt by mistake.","pending"))["choices"]


@pytest.mark.parametrize("text",["Return the shirt on #W2.","Return my shirt to gift_card_missing.",
                                  "Return and exchange my shirt.","Change the shipping address.",
                                  "Exchange my shirt for blue or green.","Exchange my shirt for yellow.",
                                  "Exchange my shirt using cash.","Exchange shirt for blue using cash."])
def test_no_out_of_scope(text):
    assert not build_space(fixture(text))["choices"]
