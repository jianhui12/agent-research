from dav.intent_probe import prefix,draft
from dav.link_evidence import evidence
from dav.op_policy import say


def example(h):
    return dict(hist=h,trace=[],y=0,writes=0,reason="stop")


def test_feasible_not_success():
    h=prefix()
    ref=draft(h)
    a=evidence(example(h),ref)
    assert a["possible"]==a["possible_no_disclosure"]==1 and not a["success"]
    assert evidence(example(h[:5]),ref)["not_read"]==1


def test_required_catalog_and_duplicates():
    h=prefix()
    ref=dict(name="exchange_delivered_order_items",kwargs=dict(draft(h)["kwargs"],new_item_ids=["201"]))
    h+=[("agent",say("What is the order number?")),("customer","I forget.")]*3
    z=evidence(example(h),ref)
    assert z["repeated_number_turns"]==2 and z["catalog_missing"]==1
    assert not z["possible"]
