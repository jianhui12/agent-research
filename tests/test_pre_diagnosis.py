from copy import deepcopy

from dav.intent_probe import prefix
from dav.link_control import targets
from dav.open_control import STOP
from dav.pre_diagnosis import set_key, row_stats, catalog_status, same_inputs
from dav.tx_policy import key, build


def test_reorder_keeps_associations():
    a=dict(name="modify_pending_order_items",kwargs=dict(item_ids=["a","b"],
           new_item_ids=["aa","bb"],order_id="#W1",payment_method_id="card"))
    b=deepcopy(a)
    b["kwargs"]["item_ids"].reverse()
    assert set_key(b)!=set_key(a)
    b["kwargs"]["new_item_ids"].reverse()
    assert set_key(b)==set_key(a) and key(b)!=key(a)
    b["kwargs"]["order_id"]="#W2"
    assert set_key(b)!=set_key(a)


def test_missing_catalogs_count_even_without_order():
    ref=targets()["single_color"][0]
    assert catalog_status([],ref)=={"catalog_needed":1}
    assert not catalog_status([],{"kwargs":{}})


def test_ended_yes_is_not_a_valid_confirmation():
    h=prefix()
    a=build("v41",[],"",None)
    a.audit_candidates=True
    q=a.run(h,lambda:18.)
    assert a.ticket
    ref=deepcopy(a.ticket["action"])
    h.extend([("agent",q),("customer","Yes. "+STOP)])
    e=dict(hist=h,trace=a.trace,writes=0,reason="stop",y=0)
    c=row_stats(e,ref)
    assert c["after_disclosure"]==c["stopped"]==c["disclosed"]==1
    assert not (c["valid"] or c["submitted"] or c["strict"])


def test_two_solvers_on_same_prefix_without_new_customer():
    h=prefix()
    a=build("v40",[],"",None)
    a.run(h,lambda:18.)
    c=same_inputs(dict(hist=h,trace=a.trace),a.ticket["action"])
    assert c["sites"]==1 and c["v40_ready"]==c["v41_ready"]==1
    assert c["ready_win"]==c["ready_loss"]==0
