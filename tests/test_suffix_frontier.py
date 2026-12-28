"""公开字段、影子提案与授权严格分开。"""
import json
import pytest

from dav.op_policy import action, say
from dav.suffix_binding import propose, variant
from dav.suffix_frontier import assess, frontier


def fixture():
    item = dict(name="Shirt", item_id="1", product_id="p", options={"color": "red"})
    user = dict(user_id="u", payment_methods={"card": {}}, orders=["#W1"])
    order = dict(order_id="#W1", user_id="u", status="delivered",
                 payment_history=[dict(payment_method_id="card", transaction_type="payment")],
                 items=[item])
    cat = dict(product_id="p", variants={"1": dict(available=True, options=item["options"]),
              "2": dict(available=True, options={"color": "blue"})})
    h = [("customer", "Please exchange shirt #W1 for blue, original payment."),
         ("agent", action("find_user_id_by_email", email="e")), ("tool", "u"),
         ("agent", action("get_user_details", user_id="u")), ("tool", json.dumps(user)),
         ("agent", action("get_order_details", order_id="#W1")), ("tool", json.dumps(order)),
         ("agent", action("get_product_details", product_id="p")), ("tool", json.dumps(cat))]
    ref = action("exchange_delivered_order_items", order_id="#W1", item_ids=["1"],
                 new_item_ids=["2"], payment_method_id="card")
    return h, item, cat, ref


def test_shadow_only_unique_active_variants():
    h, item, cat, ref = fixture()
    assert not propose(h[:-2])
    assert propose(h) == ref
    assert not propose(h + [("agent", say("Please check")), ("customer", "Yes, but use another card")])
    assert not propose(h + [("agent", ref), ("tool", "{}")])
    cat["variants"]["3"] = cat["variants"]["2"]
    assert variant(item, cat, "blue") is None
    assert variant(item, cat, "red or blue") is None
    cat["variants"]["2"]["available"] = False
    assert variant(item, cat, "blue") is None


def test_visibility_does_not_imply_approval():
    h, _, _, ref = fixture()
    assert [assess(h[:i], ref) for i in (5, 7, 9)] == [0, 3, 4]
    ref["kwargs"]["payment_method_id"] = "unseen"
    assert assess(h, ref) == 2
    ref["kwargs"]["item_ids"] = ["other"]
    assert assess(h, ref) == 1


def test_observed_opportunities_not_after_terminal_or_first_write():
    h, _, _, ref = fixture()
    nodes = [["action", "x", "y", ["db", "ticket", 10., 18-j, 2]] for j in range(5)]
    h += [("agent", say("Anything else?")), ("customer", "###STOP###")]
    e = dict(hist=h, nodes=nodes, writes=0)
    s = frontier(e, [ref])
    assert s["fields_visible"] == s["with_template_time"] == s["shadow_new_exact"] == 1
    assert s["users_new_full"] == 1 and s["shadow_other"] == 0
    nodes[-1][3][2] = 1.
    assert frontier(e, [ref])["with_template_time"] == 0
    e["trace"] = [dict(kind="candidate", index=9, source="draft", action=ref)]
    assert frontier(e, [ref])["shadow_new_exact"] == 0
    nodes.append(["action", "x", "y", ["db", "ticket", 1., 13, 2]])
    with pytest.raises(ValueError):
        frontier(e, [ref])


def test_return_and_cancel_need_scoped_evidence():
    h, _, _, _ = fixture()
    h[0] = ("customer", "Return shirt #W1 to original card")
    assert propose(h)["name"] == "return_delivered_order_items"
    h[0] = ("customer", "Cancel #W1 as no longer needed")
    assert propose(h) is None
    h[6] = ("tool", h[6][1].replace("delivered", "pending"))
    assert propose(h)["name"] == "cancel_pending_order"
    h[0] = ("customer", "Cancel #W1 and #W2 as no longer needed")
    assert propose(h) is None
