from dav.op_policy import *


def test_version_12():
    p=build('v12',[],"",None)
    assert type(p).__name__=='V12'
    h=[("agent",action("find_user_id_by_email")),("tool","u"),
       ("agent",action("get_order_details",order_id="#W1")),
       ("tool",'{"user_id":"u","order_id":"#W1","status":"pending"}')]
    a=action("cancel_pending_order",order_id="#W1",reason="ordered by mistake")
    ev=dict(index=len(h),draft=a,vote=1)
    assert outstanding(h,say("I will process."),ev)==a
    assert outstanding(h,say("Which reason?"),ev) is None
    ev["vote"]=2
    assert outstanding(h,say("Confirm?"),ev)==a
    assert outstanding(h+[("customer","no")],say("Confirm?"),ev) is None
    ev["draft"]=action("cancel_pending_order",order_id="#W2",reason="ordered by mistake")
    assert outstanding(h,say("Confirm?"),ev) is None
