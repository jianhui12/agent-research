from dav.live_agent import policy,say


def test_version_4():
    p=policy('v4')
    assert type(p).__name__=='V4'
    h=[("agent",{"name":"find_user_id_by_email"}),("tool","u"),("customer","W123")]
    a={"name":"get_order_details","kwargs":{"order_id":"W123"}}
    assert p.eligible(h,a) and p.select(h,a,None,0)["kwargs"]["order_id"]=="#W123"
    assert not p.eligible(h[-1:],a)
    assert not p.eligible(h,dict(a,kwargs={"order_id":"W2"}))
