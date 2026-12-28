from dav.live_agent import policy,say


def test_version_3():
    p=policy('v3')
    assert type(p).__name__=='V3'
    d={"name":"cancel_pending_order","kwargs":{"order_id":"#W1"}}
    assert "No change" in p.select([],d,say("I will cancel."),1)["kwargs"]["content"]
    assert p.select([("customer","yes")],d,d,1)==d
    assert p.select([],d,d,1)["name"]=="respond"
