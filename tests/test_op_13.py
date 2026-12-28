from dav.op_policy import *


def test_version_13():
    p=build('v13',[],"",None)
    assert type(p).__name__=='V13'
    h=[("agent",action("find_user_id_by_email")),("tool","u"),
       ("agent",action("get_order_details",order_id="#W1")),
       ("tool",'{"user_id":"u","order_id":"#W1","status":"pending"}')]
    a=action("cancel_pending_order",order_id="#W1",reason="ordered by mistake")
    p.plan=lambda h,left:a
    q=p.run(h,lambda:20)
    s=q["kwargs"]["content"]
    assert "not submitted" in s and "#W1" in s and "ordered by mistake" in s
    assert p.run(h+[("agent",q),("customer","Yes.")],lambda:12)==a
    assert p.ticket is None
