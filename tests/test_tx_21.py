from dav.tx_policy import system_read,say


def test_read(monkeypatch):
    items=[dict(name="Phone",product_id="p")]
    monkeypatch.setattr("dav.tx_policy.lookup",lambda h:("u",{},{"O":{"items":items}}))
    h=[("customer","Please exchange my phone and laptop.")]
    q=say("Can you provide the item IDs?")
    a=system_read(h,q)
    assert a["kwargs"]=={"product_id":"p"}
    assert not system_read(h+[("agent",a),("tool","{}")],q)
    assert not system_read(h,say("Is this correct?"))
    items.append(dict(name="Laptop",product_id="l"))
    assert not system_read(h,q)
