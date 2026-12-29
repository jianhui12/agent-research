"""测试修订发生在偏好层，不改变客户、订单或原支付方式。"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import pytest

from dav import pre_revision as rev


def fixture():
    vs = {str(i):dict(item_id=str(i), options=dict(color=c, size=s), price=price, available=i!=4)
          for i,(c,s,price) in enumerate([("black","M",10),("red","S",11),("red","L",12),
                                           ("blue","M",13),("white","M",10)])}
    user = dict(email="u@example.org", name=dict(first_name="Ann",last_name="Ray"),
                address=dict(zip="05050"), orders=["#W1"],
                payment_methods={"card":dict(source="gift_card",balance=3)})
    order = dict(order_id="#W1", status="pending", user_id="u",
                 payment_history=[dict(transaction_type="payment",payment_method_id="card")],
                 items=[dict(vs["0"],name="Shirt",product_id="P"),dict(name="Lamp",item_id="5")])
    return dict(users={"u":user}, orders={"#W1":order}, products={"P":dict(variants=vs)}), order


def test_revision_matches_minimum_feasible_change():
    data, order = fixture()
    frozen = deepcopy(data)
    d, a, b, text = rev._pair(data, order, "modify")
    assert d == 1 and {a["new_item_ids"][0],b["new_item_ids"][0]} == {"1","2"}
    assert a["item_ids"] == b["item_ids"] == ["0"]
    assert "###STOP###" not in text and "size" in text
    assert frozen == data
    order["status"] = "delivered"
    assert rev._pair(data,order,"exchange")[0] == 1
    data["users"]["u"]["payment_methods"]["card"]["balance"] = 1
    assert rev._pair(data,order,"exchange") is None


def test_revision_scope_and_cancellation():
    data, order = fixture()
    _, a, b, _ = rev._pair(data,order,"cancel")
    assert {a["reason"],b["reason"]} == {"ordered by mistake","no longer needed"}
    order["status"] = "delivered"
    _, a, b, _ = rev._pair(data,order,"ret")
    assert a["item_ids"] == ["0"] and b["item_ids"] == ["0","5"]
    assert a["payment_method_id"] == b["payment_method_id"]
    with pytest.raises(ValueError,match="not enough"):
        rev._select(data,{"u"})


ROOT = Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(), reason="requires pinned tau-bench")
def test_pinned_disjoint_revisions():
    before, after, rows = rev.initial(ROOT), rev.tasks(ROOT), rev.rows(ROOT)
    assert len(before) == len(after) == len(rows) == 12
    assert sorted(Counter(t.actions[0].name for t in after).values()) == [3]*4
    info = rev.summary(ROOT)
    assert info["overlap"] == 0 and sum(info["changed_fields"].values()) == 6
    for i,(x,y,r) in enumerate(zip(before,after,rows)):
        assert r["id"] == f"retail/rev41/{i}" and r["group"] == rev.group(x.user_id)
        assert x.user_id == y.user_id and x.instruction == y.instruction
        assert x.actions[0].name == y.actions[0].name and x.actions[0].kwargs != y.actions[0].kwargs
        assert x.actions[0].kwargs["order_id"] == y.actions[0].kwargs["order_id"]
    before[0].actions.clear()
    assert rev.initial(ROOT)[0].actions
