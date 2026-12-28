from dav.tx_policy import supported,margin,tail_need,action


def test_payment_evidence(monkeypatch):
    monkeypatch.setattr("dav.tx_policy.account",lambda h:{"payment_methods":{"paypal_17":{}}})
    monkeypatch.setattr("dav.tx_policy.shortfall",lambda h,a:False)
    a=action("modify_pending_order_payment",order_id="o",payment_method_id="paypal_17")
    assert supported([("customer","Switch to paypal_17")],a)
    assert not supported([("customer","Not paypal_17")],a)
    assert not supported([("customer","Use paypal_171")],a)


def test_tail_margin():
    d,r=margin(.64,7,6,False,0)
    assert r>d
    d,r=margin(.64,7,6,False,1)
    assert r<d
    d,r=margin(.96,14,10,True,0)
    assert r<d


def test_open_orders(monkeypatch):
    monkeypatch.setattr("dav.tx_policy.account",lambda h:{"orders":["#W1","#W2"]})
    a=action("cancel_pending_order",order_id="#W1")
    assert tail_need([("customer","cancel W1 and W2")],a)==1
    assert not tail_need([("customer","cancel W1 and W9")],a)
