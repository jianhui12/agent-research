from dav.live_agent import policy,say


def test_version_5():
    p=policy('v5')
    assert type(p).__name__=='V5'
    x=dict(name="cancel_pending_order",kwargs={"order_id":"#W45","reason":"ordered by mistake"})
    h=[("agent",say("Cancel #W45, ordered by mistake?")),("customer","Yes.")]
    assert p.constrain(h,x)==x
    h[-1]=("customer","Yes but not that one")
    assert p.constrain(h,x)["name"]=="respond"
    h[-1]=("customer","Yes, no longer needed")
    assert p.constrain(h,x)["name"]=="respond"
