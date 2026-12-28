from dav.tx_policy import linked_yes,say,action


def test_linked(monkeypatch):
    monkeypatch.setattr("dav.tx_policy.lookup",lambda h:("u",{},{}))
    monkeypatch.setattr("dav.tx_policy.account",lambda h:{"orders":["#W1","#W2"]})
    monkeypatch.setattr("dav.tx_policy.admissible",lambda h,a:True)
    a,b=[action("cancel_pending_order",order_id=x,reason="ordered by mistake") for x in ("#W1","#W2")]
    q=say("Cancel order #W2 by mistake?")
    h=[("agent",a),("tool",'{"user_id":"u","order_id":"#W1","status":"cancelled"}'),("agent",q)]
    msg="Yes, that's correct too. Please go ahead."
    def try_it(s):
        return linked_yes(h+[("customer",s)],(2,q,b))
    assert try_it(msg)==b
    for tail in (" if free", " except W1"," ###STOP###"," but wait"," and change the address"):
        assert not try_it(msg+tail)
    h[1]=("tool","Error")
    assert not try_it(msg)
