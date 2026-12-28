from dav.op_policy import *


def test_version_15():
    p=build('v15',[],"",None)
    assert type(p).__name__=='V15'
    h=[("agent",action("find_user_id_by_email")),("tool","u"),
       ("agent",action("get_order_details",order_id="#W1")),
       ("tool",'{"user_id":"u","order_id":"#W1","items":[{"item_id":"a","product_id":"p"}]}')]
    a=action("modify_pending_order_items",item_ids=["a"],order_id="#W1")
    b=p.before_write(h,a)
    assert b==action("get_product_details",product_id="p")
    assert p.before_write(h+[("agent",b),("tool","Error: unavailable")],a) is None
    assert not p.before_write(h,action("modify_pending_order_items",order_id="#W2",item_ids=["a"]))
    assert not p.before_write(h,say("hello"))
