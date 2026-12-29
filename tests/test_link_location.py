from copy import deepcopy
import json

import pytest

from dav.intent_probe import prefix
from dav.link_location import ASK_ITEMS, ASK_MORE, ASK_ONE, ASK_STATE, locate
from dav.open_intake import ASK_LOGIN, ASK_ORDER
from dav.op_policy import action, say


def profile(text,n=2):
    h = prefix()[:5]
    h[0] = ("customer",text)
    user = json.loads(h[-1][1])
    user.pop("user_id")
    user["orders"] = [f"#W{i+1}" for i in range(n)]
    h[-1] = ("tool",json.dumps(user))
    return h


def read(i,status="delivered",names=("Shirt",),uid="test_user"):
    oid = f"#W{i}"
    items = [dict(name=n,item_id=str(1100+10*i+j)) for j,n in enumerate(names)]
    o = dict(order_id=oid,user_id=uid,status=status,items=items)
    return [("agent",action("get_order_details",order_id=oid)),("tool",json.dumps(o))]


def reply(q,s):
    return [("agent",say(q)),("customer",s)]


@pytest.mark.parametrize("start,later,expected",[
    ("I need exchanges.","I'd like to make a change.","#W1"),
    ("Exchange my shirt.","Change the color.","#W1"),
    ("I need changes.","Make the shirt green.","#W2"),
    ("I need to return an item.","I want to make changes.","#W1"),
    ("I need to cancel.","I want a refund.","#W2"),
    ("I want an exchange.","Actually cancel the order.","#W2"),
    ("My order.","Not delivered yet.","#W2")])
def test_status_and_transaction_priority(start,later,expected):
    h = profile(start)+read(1)+read(2,"pending")+reply("What should I do?",later)
    old = deepcopy(h)
    assert locate(h)==(None,expected)
    assert old==h


def test_scan_six_before_inferring_and_never_guess_seven():
    h = profile("Exchange a shirt. I don't know my order number.",6)
    for i in range(1,7):
        assert locate(h)==(read(i)[0][1],None)
        h += read(i,"pending" if i>1 else "delivered")
    assert locate(h)==(None,"#W1")
    h = profile("Exchange the shirt.",7)
    assert locate(h)==(say(ASK_ORDER),None)
    assert locate(h+reply(ASK_ORDER,"I don't know."))==(None,None)
    h += reply(ASK_ORDER,"W6.")
    assert locate(h)==(read(6)[0][1],None)
    assert locate(h+read(6))==(None,"#W6")


def test_name_and_item_id_intersection_and_no_partial_match():
    h = profile("Exchange my shirt and trousers.",3)
    h += read(1)+read(2,names=("Shirt","Trousers"))+read(3,names=("Trousers",))
    assert locate(h)==(None,"#W2")
    h[0] = ("customer","Exchange my shirt. Item ID 1120.")
    assert locate(h)==(None,"#W2")
    h[0] = ("customer","Exchange the shirt and item number 1130.")
    assert locate(h)[1] is None
    h[0] = ("customer","Exchange shirt item ID 9999.")
    assert locate(h)[1] is None
    h = profile("Exchange the electric tea kettle.")
    h += read(1,names=("Tea Kettle",))+read(2,names=("Electric Tea Kettle",))
    assert locate(h)==(None,"#W2")


def test_alternative_questions_and_public_correction():
    h = profile("Help with my order.")+read(1)+read(2,names=("Shirt","Trousers"))
    h += reply(ASK_ORDER,"I don't remember.")
    for q,s in ((ASK_STATE,"Delivered."),(ASK_ITEMS,"The shirt."),(ASK_MORE,"Not sure.")):
        assert locate(h)==(say(q),None)
        h += reply(q,s)
    assert locate(h)==(None,None)
    assert locate(h+reply("Anything else?","Trousers too."))==(None,"#W2")


def test_multiple_orders_foreign_id_and_explicit_repair():
    h = profile("Return an item on #W1 or W2.",3)
    h += read(1)+read(2,names=("Shoes",))+read(3,names=("Shoes",))
    assert locate(h)==(say(ASK_ITEMS),None)
    assert locate(h+reply(ASK_ITEMS,"Shoes."))==(None,"#W2")
    h = profile("Exchange the item on order #W9999.")
    assert locate(h)==(say(ASK_ONE),None)
    h += reply(ASK_ONE,"Actually #W2.")
    assert locate(h)==(read(2)[0][1],None)
    assert locate(h+read(2))==(None,"#W2")
    assert locate(h+read(2,uid="other_user"))==(None,None)


def test_authentication_and_failed_read_are_not_evidence():
    assert locate([("customer","Exchange my shirt.")])==(say(ASK_LOGIN),None)
    h = profile("Exchange my shirt.")
    assert locate(h[:3])==(h[3][1],None)
    bad = deepcopy(h)
    bad[3][1]["kwargs"]["user_id"]="foreign"
    assert locate(bad)==(None,None)
    h += read(1)+read(2)
    h[-1] = ("tool","Error: not found")
    assert locate(h)[1] is None
    assert locate(h+reply(ASK_ONE,"Yes. ###STOP###"))==(None,None)
    assert locate(h+[("agent",action("cancel_pending_order",order_id="#W1")),("tool","{}")])==(None,None)
