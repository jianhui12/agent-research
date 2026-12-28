from dav.live_agent import policy,say


def test_version_1():
    p=policy('v1')
    assert type(p).__name__=='V1'
    a=dict(name="cancel_pending_order",kwargs={"order_id":"#W123"})
    assert "#W123" in p.select([],a,say("I will proceed."),1)["kwargs"]["content"]
    q=say("Will you confirm?")
    assert p.select([],a,q,1)==q
