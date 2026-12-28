from dav.live_agent import policy,say


def test_version_7():
    p=policy('v7')
    assert type(p).__name__=='V7'
    h=[("customer","Exchange the lamp"),("agent",dict(name="get_order_details",kwargs={"order_id":"#W1"})),
       ("tool",'{"items":[{"name":"Lamp","product_id":"A"}]}')]
    q=say("Do you know the item ID?")
    assert p.prerequisite(h,q)["kwargs"]=={"product_id":"A"}
    h[-1]=("tool",'{"items":[{"name":"Lamp","product_id":"A"},{"name":"Lamp","product_id":"B"}]}')
    assert p.prerequisite(h,q) is None
