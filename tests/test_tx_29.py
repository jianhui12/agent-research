from dav.tx_policy import receipt,action
import json


def test_receipt(monkeypatch):
    monkeypatch.setattr("dav.tx_policy.lookup",lambda h:("u",{},{"o":{}}))
    monkeypatch.setattr("dav.tx_policy.cancellation_chain",lambda h:[])
    a=action("modify_pending_order_payment",order_id="o",payment_method_id="p")
    r=dict(user_id="u",order_id="o",status="pending",payment_history=[{}])
    def ans():
        return receipt([("agent",a),("tool",json.dumps(r))])
    assert not ans()
    r["payment_history"].append(dict(transaction_type="payment",payment_method_id="p"))
    assert ans()["name"]=="respond"
    r["user_id"]="v"
    assert not ans()
    assert not receipt([("agent",a),("tool","Error: no")])
    monkeypatch.setattr("dav.tx_policy.cancellation_chain",lambda h:[a])
    r["user_id"]="u"
    assert not ans()
