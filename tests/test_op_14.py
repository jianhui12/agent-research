from dav.op_policy import *


def test_version_14():
    p=build('v14',[],"",None)
    assert type(p).__name__=='V14'
    for yes in ["Yes, that's right. Go ahead.","Yes! That looks right to me. Please proceed.","Yes, just do it."]:
        assert assent(yes)
    for no in ["Yes, except the bag","No, yes","Yes, don't","Yes, charge another card",
               "Yes, change the refund","Yes unless I object","Yes, not that one","Yes?","Yesterday"]:
        assert not assent(no)
    a=action("cancel_pending_order",order_id="#W1",reason="ordered by mistake")
    h=[("agent",action("find_user_id_by_email")),("tool","u"),
       ("agent",action("get_order_details",order_id="#W1")),
       ("tool",'{"user_id":"u","order_id":"#W1","status":"pending"}')]
    p.plan=lambda h,left:a
    q=p.run(h,lambda:10)
    assert p.run(h+[("agent",q),("customer","Yes, that's right.")],lambda:8)==a
    assert p.ticket is None
