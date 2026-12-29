from copy import deepcopy
import json
import pytest

from dav.intent_probe import prefix
from dav.open_joint import group, joint, make
from dav.open_control import database, D
from dav.op_policy import action
from dav.tx_policy import build


def two():
    h = prefix()
    h[0] = ("customer","I would like to exchange a shirt and pants.")
    order = json.loads(h[-1][1])
    db = database(D)
    order["items"] = next(iter(db["orders"].values()))["items"]
    h[-1] = ("tool",json.dumps(order))
    db["products"]["502"]["variants"]["301"] = dict(
        item_id="301",price=27.,available=True,options=dict(color="white",size="large"))
    return h,db


def test_partial_never_disclosed_and_no_cross_item_approval():
    h,db = two()
    a = make("v38",[],"",None)
    a.audit_candidates=True
    for pid in ("501","502"):
        x = a.run(h,lambda:15.)
        assert x==action("get_product_details",product_id=pid) and a.ticket is None
        h += [("agent",x),("tool",json.dumps(db["products"][pid]))]
    for item,answer in [("Shirt","Blue."),("Pants","White.")]:
        q = a.run(h,lambda:15.)
        assert item in q["kwargs"]["content"] and a.ticket is None
        h += [("agent",q),("customer",answer)]
    first = a.run(h,lambda:15.)
    assert a.ticket and a.ticket["action"]["kwargs"]["new_item_ids"]==["201","301"]
    assert "USD 1.00" in first["kwargs"]["content"]
    h += [("agent",first),("customer","Actually make the shirt green.")]
    second = a.run(h,lambda:15.)
    assert a.ticket and "USD 2.00" in second["kwargs"]["content"]
    h += [("agent",second),("customer","Yes.")]
    assert a.run(h,lambda:15.)["kwargs"]["new_item_ids"]==["202","301"]


def test_unattributed_revision_not_attached():
    h,_ = two()
    items = json.loads(h[-1][1])["items"]
    turns = [("","exchange the shirt and pants")]
    assert len(group(turns,items)[0])==2
    assert not group(turns+[("","actually green instead")],items)[0]
    assert not group(turns+[("","use black and my gift card")],items)[0]
    assert not group(turns,items+[deepcopy(items[0])])[0]


@pytest.mark.parametrize("arm",["v38","fixed38"])
def test_target_outside_nonempty_first_set(arm):
    h,db = two()
    h[0] = ("customer","Exchange the shirt for blue, any size.")
    a = make(arm,[],"",None)
    req = a.run(h,lambda:16.)
    h += [("agent",req),("tool",json.dumps(db["products"]["501"]))]
    first = a.run(h,lambda:16.)
    assert first["name"]=="respond" and a.ticket is None
    assert len(a.anchor)==2
    h += [("agent",first),("customer","Green in medium instead.")]
    second = a.run(h,lambda:15.)
    assert second["name"]=="respond"
    if arm=="fixed38":
        assert a.paused and not a.ticket
    else:
        assert a.ticket["action"]["kwargs"]["new_item_ids"]==["202"]
        assert a.ticket["action"] not in a.anchor


def test_bad_order_data_and_dual_intent():
    h,_ = two()
    h[0]=("customer","Exchange the shirt and cancel the other order, exchange please.")
    assert not (joint(h,None) or {}).get("choices")
    h[0]=("customer","Please exchange both items, the shirt.")
    assert joint(h,None)["missing"]=="item"


def test_registry_and_untouched_cancellation():
    for arm in ("v38","passive38","freeze38","flat38","fixed38"):
        assert build(arm,[],"",None)
    with pytest.raises(ValueError):
        build("oops38",[],"",None)
    h,_ = two()
    h[0] = ("customer","Please cancel my order.")
    assert joint(h,None) is None
