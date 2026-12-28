from dav.tx_policy import next_order


def test_new_order(monkeypatch):
    monkeypatch.setattr("dav.tx_policy.account",lambda h:{"orders":["#W1","#W2"]})
    h=[("customer","Please cancel W2 and #W1.")]
    a=next_order(h)
    assert a["kwargs"]["order_id"]=="#W2"
    h.extend([("agent",a),("tool","{}")])
    b=next_order(h)
    assert b["kwargs"]["order_id"]=="#W1"
    assert next_order(h+[("agent",b),("tool","Error")]) is None
    assert next_order(h+[("customer","And W3")]) is None
