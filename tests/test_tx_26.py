from dav.tx_policy import missing_group,action


def test_bundle(monkeypatch):
    items=[dict(name="Tee",product_id="p"),dict(name="Mug",product_id="m")]
    d={"o":dict(items=items,status="pending")}
    monkeypatch.setattr("dav.tx_policy.lookup",lambda h:("u",{},d))
    h=[("customer","Please change tee and mug")]
    a,b=missing_group(h)
    assert missing_group(h+[("agent",a),("tool","{}")])==[b]
    assert not missing_group([("customer","please change tee")])
    assert not missing_group(h+[("agent",action("cancel_pending_order",order_id="o")),
                                ("tool",'{"status":"cancelled"}')])
    d["o2"]=d["o"]
    assert not missing_group(h)
