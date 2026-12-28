from dav.live_agent import policy,say


def test_version_6():
    p=policy('v6')
    assert type(p).__name__=='V6'
    a=dict(name="modify_pending_order_items",kwargs={"order_id":"#W1","item_ids":["A"]})
    h=[("customer","order #W1")]
    read=p.prerequisite(h,a)
    assert read["name"]=="get_order_details"
    h.extend([("agent",read),("tool",'{"items":[{"item_id":"A","product_id":"P"}]}')])
    read=p.prerequisite(h,a)
    assert read["kwargs"]=={"product_id":"P"}
    h.extend([("agent",read),("tool","Error: unknown")])
    assert not p.prerequisite(h,a)
