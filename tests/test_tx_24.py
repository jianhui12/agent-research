from dav.tx_policy import cancellation_chain,action


def test_scope(monkeypatch):
    orders={"#W1":{"status":"pending"},"#W2":{"status":"pending"}}
    monkeypatch.setattr("dav.tx_policy.lookup",lambda h:("u",{},orders))
    monkeypatch.setattr("dav.tx_policy.account",lambda h:{"orders":list(orders)})
    h=[("customer","Cancel W2 and W1. Both were mistakes.")]
    a,b=cancellation_chain(h)
    assert a["kwargs"]["order_id"]=="#W2"
    assert not cancellation_chain(h+[("customer","wait!")])
    assert not cancellation_chain([("customer","Do not cancel W1, it is a mistake.")])
    post=h+[("customer","yes"),("agent",a)]
    assert not cancellation_chain(post+[("tool","Error")])
    assert [b]==cancellation_chain(post+[("tool",'{"order_id":"#W2","status":"cancelled"}')])
    assert not cancellation_chain([("customer","Cancel W1 and W3 by mistake.")])
