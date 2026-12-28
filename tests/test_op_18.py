from dav.op_policy import *


def test_version_18():
    p=build('v18',[],"",None)
    assert type(p).__name__=='V18'
    read=action("get_product_details",product_id="P")
    it=dict(name="Bag",item_id="A",product_id="P",options={"color":"black"})
    o=dict(user_id="u",order_id="#W1",status="pending",items=[it])
    c=dict(product_id="P",variants={"B":dict(options={"color":"blue"},available=True)})
    h=[("agent",action("find_user_id_by_email")),("tool","u"),
       ("agent",action("get_order_details",order_id="#W1")),("tool",compact(o)),("customer","I want a blue Bag")]
    a=action("modify_pending_order_items",order_id="#W1",item_ids=["A"],new_item_ids=["bad"],payment_method_id="card")
    p.clock=lambda:12
    assert p.probe(h,a)==read
    h.extend([("agent",read),("tool",compact(c))])
    b=catalogue_repair(h,a,read)
    assert b["kwargs"]["new_item_ids"]==["B"] and b["kwargs"]["payment_method_id"]=="card"
    assert a["kwargs"]["new_item_ids"]==["bad"]
    h[-3]=("customer","I want a Bag but not blue")
    assert not catalogue_repair(h,a,read)
    c["variants"]["C"]=c["variants"]["B"]
    h[-3]=("customer","I want a blue Bag")
    h[-1]=("tool",compact(c))
    assert not catalogue_repair(h,a,read)
