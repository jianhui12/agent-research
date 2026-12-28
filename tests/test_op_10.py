import json
from dav.op_policy import action,build,identity,lookup,admissible,approval


def test_gate_and_profile():
    auth=[("customer","return my order"),("agent",action("find_user_id_by_email")),("tool","u_1")]
    raw=action("cancel_pending_order",order_id="#W1",reason="ordered by mistake")
    assert not admissible(auth,raw)
    p=build("v10",[],"",None)
    read=p.run(auth,lambda:20)
    assert read==action("get_user_details",user_id="u_1")
    assert not identity(auth+[auth[1],("tool","u_2")])
    hist=auth+[("agent",action("get_order_details",order_id="#W1")),
               ("tool",json.dumps(dict(order_id="#W1",user_id="u_1",status="pending")))]
    assert not lookup(hist[:2]+[("tool","u_9")]+hist[3:])[2]
    assert admissible(hist,raw)
    p.plan=lambda h,left:raw
    q=p.run(hist,lambda:20)
    assert q["name"]=="respond"
    assert p.run(hist+[("agent",q),("customer","Yes, please.")],lambda:19)==raw
    assert not approval("Yes, but use a different card")
    assert not approval("No")


def test_account_binding():
    h=[("customer","change"),("agent",action("find_user_id_by_email")),("tool","Error: user not found")]
    assert identity(h) is None
    assert not admissible(h,action("modify_user_address",user_id="u"))
