"""只构造公开身份、订单、目录与对话。"""
from copy import deepcopy
import json
import pytest

from dav.intent_probe import CARD, GIFT, prefix
from dav.intent_scope import ticket, valid
from dav.link_bundle import bundle
from dav.open_space import CHANGE, EXCHANGE
from dav.op_policy import action, say


def fixture(request,status="pending",n=2):
    h=prefix()
    h[0]=("customer",request)
    o=json.loads(h[-1][1])
    o["status"]=status
    catalog=[]
    for i,(name,field) in enumerate((("Trail Lamp","water resistance"),("Desk Mat","waterproof"))):
        x=o["items"][i]
        x.update(name=name,options={"color":"white",field:"no"})
        variants={str(int(x["item_id"])+100*j):dict(
            price=x["price"]+j,options={"color":color,field:flag},available=color!="yellow")
            for j,(color,flag) in enumerate((("white","no"),("blue","yes"),("green","yes"),
                                            ("blue","no"),("green","no"),("yellow","yes")))}
        catalog.append(dict(product_id=x["product_id"],variants=variants))
    h[-1]=("tool",json.dumps(o))
    for cat in catalog[:n]:
        h+=[("agent",action("get_product_details",product_id=cat["product_id"])),("tool",json.dumps(cat))]
    return h


def reply(h,text,q="Which items and what changes?"):
    return h+[("agent",say(q)),("customer",text)]


PAIR="Trail Lamp blue, water resistant, and Desk Mat green, waterproof yes."


@pytest.mark.parametrize("opening,status,op",[
    ("I'd like to modify a couple of items on my pending order.","pending",CHANGE),
    ("I want to make some changes to my order.","pending",CHANGE),
    ("I can't remember my order number, but I need to modify two items.","pending",CHANGE),
    ("I need to make some exchanges.","delivered",EXCHANGE),
    ("Can you help me with two exchanges on my order?","delivered",EXCHANGE),
])
def test_open_to_joint(opening,status,op):
    h=fixture(opening,status)
    s=bundle(h,None,"#W1")
    assert s["missing"]=="item" and not s["choices"] and s["operation"]==op
    h=reply(h,PAIR)
    original=deepcopy(h)
    a,=bundle(h,None,"#W1")["choices"]
    assert h==original
    assert a==action(op,order_id="#W1",item_ids=["101","102"],new_item_ids=["201","302"],
                     payment_method_id=CARD)
    assert ticket(h,a)


def test_supplement_no_order_number_and_identity():
    h=fixture("I want to modify two items.")
    h=reply(h,"My name is Jane Doe and my ZIP code is 12345. I don't remember the order number.",
            "What is the name and ZIP code?")
    h=reply(h,PAIR)
    a,=bundle(h,None,"#W1")["choices"]
    assert a["name"]==CHANGE
    t=ticket(h,a)
    assert t and not valid(h,t)
    h=reply(h,"I don't remember my order ID, and don't make the change.")
    assert not bundle(h,None,"#W1")["choices"]


def test_catalog_read_and_partial_fail_closed():
    for i in range(2):
        h=fixture("Please modify the "+PAIR,n=i)
        s=bundle(h,None,"#W1")
        assert not s["choices"] and s["read"]==action("get_product_details",product_id=str(501+i))
    h=fixture("Modify the lamp and mat.")
    h=reply(h,"Blue, water resistance to be yes.","For the Trail Lamp, what changes?")
    s=bundle(h,None,"#W1")
    assert not s["choices"] and s["focus"][0]=="Desk Mat"
    h=reply(h,"Green and waterproof.","For the Desk Mat, what changes?")
    a,=bundle(h,None,"#W1")["choices"]
    assert a["kwargs"]["new_item_ids"]==["201","302"]


def test_rebuild_price_and_joint_payment():
    h=fixture("Modify the lamp and mat to blue and green respectively.")
    a,=bundle(h,None,"#W1")["choices"]
    assert a["kwargs"]["new_item_ids"]==["401","502"]
    t=ticket(h,a,"brief")
    h+=[("agent",t["ask"]),("customer","Actually make the second blue and waterproof. Use "+GIFT+".")]
    assert not valid(h,t)
    b,=bundle(h,a,"#W1")["choices"]
    assert b["kwargs"]==dict(a["kwargs"],new_item_ids=["401","202"],payment_method_id=GIFT)
    u=ticket(h,b,"brief")
    assert u["scope"]["amount"]!=t["scope"]["amount"] and not valid(h,u)
    h+=[("agent",u["ask"]),("customer","Yes.")]
    assert valid(h,u) and not valid(h,t)


@pytest.mark.parametrize("text",[
    "No thanks.", "I don't remember the order number. Stop.", "Use #W42 instead.",
    "Modify the shipping address too.", "Also return the mat.", "Only if it is cheaper.",
    "Actually change that one to green.", "Mat yellow, waterproof yes.", "Wait.",
    "Yes. ###STOP###", "Change my payment method too.",
])
def test_ambiguity_or_withdrawal(text):
    h=fixture("Please modify "+PAIR)
    a,=bundle(h,None,"#W1")["choices"]
    assert not bundle(reply(h,text),a,"#W1")["choices"]


@pytest.mark.parametrize("text",["Cancel my order.","Change my payment method.",
                                  "Return the lamp.","Change my address."])
def test_non_item_route(text):
    assert bundle(fixture(text),None,"#W1") is None


def test_other_account_or_incompatible_operation():
    h=fixture("Exchange the lamp for blue.")
    assert bundle(h,None,"#W1")["missing"]=="operation"
    assert not bundle(h,None,"#W9")["choices"]
    h=fixture("Modify a couple of items, the lamp blue.")
    assert bundle(h,None,"#W1")["missing"]=="item"
