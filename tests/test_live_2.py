from dav.live_agent import policy,say


def test_version_2():
    p=policy('v2')
    assert type(p).__name__=='V2'
    h=[("customer","It is W123"),("agent",{"name":"find_user_id_by_email"}),("tool","u"),
       ("agent",{"name":"get_order_details","kwargs":{"order_id":"W123"}}),("tool","Error: order not found")]
    q=say("Try again?")
    assert p.select(h,q,None,0)["kwargs"]["order_id"]=="#W123"
    assert p.select(h[-2:],q,None,0)==q
    h[0]=("customer","W1234")
    assert p.select(h,q,None,0)==q
