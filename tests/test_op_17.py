from dav.op_policy import *


def test_version_17():
    p=build('v17',[],"",None)
    assert type(p).__name__=='V17'
    h=[("customer","Please cancel my order"),("agent",action("find_user_id_by_email")),("tool","u"),
       ("agent",action("get_order_details",order_id="#W1")),
       ("tool",'{"user_id":"u","order_id":"#W1","status":"pending"}')]
    q=p.run(h,lambda:15)
    assert "no longer needed" in q["kwargs"]["content"]
    a=p.run(h+[("agent",q),("customer","Yes, ordered by mistake")],lambda:12)
    assert a["name"]=="cancel_pending_order" and p.ticket is None
    for s in ["yes", "yes ordered by mistake but not now","ordered by mistake","Yes W2 ordered by mistake","Yes, no longer needed or ordered by mistake"]:
        assert cancel_choice("#W1",s) is None
    assert cancel_menu(h+[("customer","not this one")]) is None
