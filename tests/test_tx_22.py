from dav.tx_policy import action,shortfall


def test_shortfall(monkeypatch):
    card={"source":"gift_card","balance":1}
    monkeypatch.setattr("dav.tx_policy.account",lambda h:{"payment_methods":{"x":card}})
    monkeypatch.setattr("dav.tx_policy.lookup",lambda h:("u",{},{"o":{
        "payment_history":[dict(transaction_type="payment",amount=2)]}}))
    monkeypatch.setattr("dav.tx_policy.admissible",lambda h,a:True)
    a=action("modify_pending_order_payment",order_id="o",payment_method_id="x")
    assert shortfall([],a)
    assert not shortfall([("agent",a),("tool","{}")],a)
    card["balance"]=2
    assert not shortfall([],a)
    card["balance"]="1"
    assert not shortfall([],a)
