"""更改、指代和票据均用合成公开回执验证。"""
from copy import deepcopy
import json
import pytest

from dav.intent_probe import prefix, CARD, GIFT
from dav.intent_scope import ticket, valid
from dav.link_semantic import semantic
from dav.op_policy import action, say


def setup_request(first,read=2):
    h = prefix()
    h[0] = ("customer",first)
    order = json.loads(h[-1][1])
    cats = []
    for i,(name,field,old,new,colors) in enumerate((
            ("Desk Light","impact resistance","no","yes",("white","blue","black")),
            ("Rain Cover","waterproof","yes","no",("gray","blue","black")))):
        x = order["items"][i]
        x["name"] = name
        x["options"] = {"color":colors[0],field:old}
        variants = {str(int(x["item_id"])+100*j):dict(
            options={"color":color,field:val},available=True,price=x["price"]+j)
            for j,(color,val) in enumerate(((colors[0],old),(colors[1],new),
                                            (colors[2],new),(colors[1],old),(colors[2],old)))}
        cats.append(dict(product_id=x["product_id"],variants=variants))
    h[-1] = ("tool",json.dumps(order))
    for cat in cats[:read]:
        h += [("agent",action("get_product_details",product_id=cat["product_id"])),
              ("tool",json.dumps(cat))]
    return h


PAIR = "I want to exchange my Desk Light and Rain Cover."


def answer(h,text,q="Please tell me your changes."):
    return h+[("agent",say(q)),("customer",text)]


@pytest.mark.parametrize("text",[
    "Light in blue, impact resistance to be yes. Cover in black, waterproof no.",
    "The former in blue, impact resistant. The latter in black, not waterproof.",
    "First one in blue, impact resistance yes. Second one in black, waterproof to be no.",
    "Cover from gray to black, not waterproof. Light from white to blue, impact resistant.",
])
def test_two_ways_of_pointing_to_each_item(text):
    h = answer(setup_request(PAIR),text)
    before = deepcopy(h)
    a, = semantic(h)["choices"]
    assert h==before and a["kwargs"]==dict(item_ids=["101","102"],new_item_ids=["201","302"],
                                          payment_method_id=CARD,order_id="#W1")
    assert ticket(h,a)


def test_reads_and_single_focus():
    for i in (0,1):
        result = semantic(setup_request(PAIR,i))
        assert result["read"]==action("get_product_details",product_id=str(501+i))
        assert not result["choices"]
    h=setup_request(PAIR)
    assert semantic(h)["focus"][0]=="Desk Light"
    h=answer(h,"Change to blue, not white, and make it impact resistant.","For the Desk Light, what features?")
    assert semantic(h)["focus"][0]=="Rain Cover"
    h=answer(h,"Black. Please keep it waterproof.","For the Rain Cover, what features?")
    a, = semantic(h)["choices"]
    assert a["kwargs"]["new_item_ids"]==["201","502"]


def test_mapping_and_revision_reprice_both():
    h=setup_request("Exchange my Desk Light and Rain Cover for blue and black respectively.")
    a,=semantic(h)["choices"]
    assert a["kwargs"]["new_item_ids"]==["401","502"]
    t = ticket(h,a,"brief")
    h += [("agent",t["ask"]),("customer","Actually make the second blue and use "+GIFT+" instead.")]
    assert not valid(h,t)
    b,=semantic(h,a)["choices"]
    assert b["kwargs"]==dict(a["kwargs"],new_item_ids=["401","402"],payment_method_id=GIFT)
    u=ticket(h,b,"brief")
    assert u["scope"]["amount"]!=t["scope"]["amount"] and not valid(h,u)
    h += [("agent",u["ask"]),("customer","Yes.")]
    assert valid(h,u) and not valid(h,t)


@pytest.mark.parametrize("text",[
    "Actually make that one black.",
    "Use black for the first and the second only if it costs less.",
    "Make the light black or blue, cover blue.",
    "Light blue. Cover purple.",
    "Light blue. Cover black, waterproof yes and waterproof no.",
    "Light blue. Cover black, wait.",
    "Blue and black and white respectively.",
    "Light blue, cover black. Also cancel my other order.",
    "Light blue. Cover black. ###STOP###",
])
def test_no_partial_union(text):
    assert not semantic(answer(setup_request(PAIR),text))["choices"]


def test_no_unrelated_application_and_ambiguous_alias():
    assert semantic(prefix()) is None
    h=setup_request("I want to exchange a light for blue.")
    o=json.loads(h[6][1])
    o["items"][1]["name"]="Street Light"
    h[6]=("tool",json.dumps(o))
    assert not semantic(h)["choices"]
