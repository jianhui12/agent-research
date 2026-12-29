import json

import pytest

from dav.intent_probe import draft, prefix
from dav.open_intake import intake, target
from dav.op_policy import WRITES, action, say


def customer(text):
    return [("customer",text)]


def profile(ids):
    h = prefix()[:5]
    row = json.loads(h[4][1])
    row.pop("user_id")
    row["orders"] = ids
    h[4] = ("tool",json.dumps(row))
    return h


def read(oid,status="delivered",name="Shirt"):
    o = json.loads(prefix()[-1][1])
    o.update(order_id=oid,status=status,items=[dict(o["items"][0],name=name)])
    return [("agent",action("get_order_details",order_id=oid)),("tool",json.dumps(o))]


def test_no_query_by_invented_identity():
    h=customer("Please cancel order #W1.")
    assert intake(h)["name"]=="respond"
    assert intake(h+[("agent",say("Your email?"))]+customer("user@example.invalid.")) == action(
        "find_user_id_by_email",email="user@example.invalid")
    assert intake(customer("It is a@example.com or b@example.com."))["name"]=="respond"
    assert intake(customer("That old email is not me@example.invalid."))["name"]=="respond"
    assert intake(customer("It's order #W12345 and the ZIP is 01234."))["name"]=="respond"


@pytest.mark.parametrize("text",[
    "My name is Alice Brown and my ZIP code is 01234.",
    "Alice Brown, 01234",
    "First name: Alice, last name: Brown. Zip: 01234.",
    "I'm Alice Brown, postal code 01234.",
])
def test_zip_preserves_leading_zero(text):
    assert intake(customer(text)) == action("find_user_id_by_name_zip",
                                            first_name="Alice",last_name="Brown",zip="01234")


def test_second_legal_route_after_error_and_no_duplicate_query():
    h=customer("I'm Alice Brown, zip code 01234. Email is alice@example.invalid.")
    mail = intake(h)
    assert mail["name"] == "find_user_id_by_email"
    h += [("agent",mail),("tool","Error: user not found")]
    name = intake(h)
    assert name == action("find_user_id_by_name_zip",first_name="Alice",last_name="Brown",zip="01234")
    h += [("agent",name),("tool","Error: user not found")]
    assert intake(h)["name"]=="respond"


def test_cross_turn_name_zip():
    h=customer("My name is Alice Brown.")
    q=intake(h)
    assert q["name"]=="respond" and "ZIP" in q["kwargs"]["content"]
    assert intake(h+[("agent",q)]+customer("01234."))==action(
        "find_user_id_by_name_zip",first_name="Alice",last_name="Brown",zip="01234")


def test_explicit_own_order_read_once():
    h=profile(["#W2","#W1"])
    assert intake(h[:3])==action("get_user_details",user_id="test_user")
    assert intake(h)==action("get_order_details",order_id="#W1")
    h += read("#W1")
    assert target(h)=="#W1" and intake(h) is None
    h += [("agent",say("Is this correct?")),("customer","Actually order W2.")]
    assert intake(h)==action("get_order_details",order_id="#W2")
    h += [("agent",intake(h)),("tool","Error: order not found")]
    assert intake(h)["name"]=="respond"


def test_complete_scan_before_inference():
    h = profile(["#W1","#W2","#W3"])
    h[0] = ("customer","Return my shirt.")
    assert intake(h)==action("get_order_details",order_id="#W1")
    h += read("#W1")
    assert target(h) is None and intake(h)==action("get_order_details",order_id="#W2")
    h += read("#W2","pending")+read("#W3","delivered","Pants")
    assert target(h)=="#W1" and intake(h) is None
    h[-1] = read("#W3")[-1]
    assert target(h) is None and intake(h)["name"]=="respond"


def test_no_cross_account_or_unbounded_read():
    h = profile(["#W2","#W3","#W4","#W5"])
    assert intake(h)["name"]=="respond" and target(h) is None
    h[0] = ("customer","Please return the shirt.")
    assert intake(h)["name"]=="respond"
    h[0] = ("customer","Order W2 and W3.")
    assert intake(h)["name"]=="respond"
    h = profile(["#W1"])
    h[0] = ("customer","Cancel my order.")
    h += read("#W1","pending")
    h[-1] = ("tool",json.dumps(dict(json.loads(h[-1][1]),user_id="another_user")))
    assert target(h) is None and intake(h)["name"]=="respond"


def test_no_intake_after_stop_or_write():
    h=prefix()
    assert intake(h+[("agent",say("Anything else?")),("customer","Yes. ###STOP###")]) is None
    a=draft(h)
    assert a["name"] in WRITES
    assert intake(h+[("agent",a),("tool","{}")]) is None
