"""新账户生成器的确定性、可行性、隔离及接口检查。"""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from dav import pre_panel as panel


def sample(n=40):
    users, orders, products = {}, {}, {}
    for name in ("Desk", "Clock"):
        products[name] = dict(variants={
            name+"1": dict(item_id=name+"1", options={"color":"blue"}, price=40, available=True),
            name+"2": dict(item_id=name+"2", options={"color":"green"}, price=30, available=False)})
    for j in range(n):
        uid, oid = f"account{j}", f"#W{100000+j}"
        users[uid] = dict(name=dict(first_name="Jo", last_name=f"Name{j}"), orders=[oid],
                          email=f"a{j}@example.org", address={"zip":"01234"},
                          payment_methods={"card":dict(source="credit_card")})
        orders[oid] = dict(order_id=oid, user_id=uid, status="pending" if j%2 else "delivered",
                           payment_history=[dict(payment_method_id="card", transaction_type="payment")],
                           items=[dict(name=x, item_id=x+"0", product_id=x, price=32,
                                       options=dict(color="red")) for x in products])
    return dict(users=users, orders=orders, products=products)


def test_new_customers_balanced_and_stable():
    data = sample()
    old = deepcopy(data)
    blocked = {"account0", "account1"}
    a = panel._select(data, blocked, 0)
    assert data == old and blocked == {"account0", "account1"}
    data["orders"] = dict(reversed(list(data["orders"].items())))
    assert panel._select(data, blocked, 0) == a
    assert len({r[0] for r in a} - blocked) == len(a) == 24
    assert Counter((k,len(kw.get("item_ids",[]))) for _, k, kw, _ in a) == {
        (k,n):6 if k=="cancel" else 3 for k,n in panel.DESIGN}
    assert Counter(kw["reason"] for _, k, kw, _ in a if k=="cancel") == {
        "ordered by mistake":3, "no longer needed":3}
    for uid, kind, kw, text in a:
        assert data["users"][uid]["email"] in text and kw["order_id"] in text
        assert all(x not in text for x in ("###STOP###", "yes", panel.TOOLS[kind], uid))
        assert all(x not in text for x in kw.get("item_ids",[]) + kw.get("new_item_ids",[]))
        if kind in ("modify", "exchange"):
            assert "blue" in text and "green" not in text
            assert kw["new_item_ids"] == [x[:-1]+"1" for x in kw["item_ids"]]


def test_infeasible_transactions_and_duplicate_names_do_not_enter():
    data = sample()
    order = data["orders"]["#W100001"]
    method = data["users"][order["user_id"]]["payment_methods"]["card"]
    method.update(source="gift_card", balance=15)
    assert panel._offer(data, order, "modify", 2, 0) is None
    method.update(balance=16)
    assert panel._offer(data, order, "modify", 2, 0)
    assert panel._offer(data, order, "exchange", 2, 0) is None
    order["items"][1]["name"] = order["items"][0]["name"]
    assert panel._offer(data, order, "modify", 1, 0) is None
    with pytest.raises(ValueError, match="insufficient"):
        panel._select(data, set(data["users"]), 0)


def test_no_ambiguous_sku_or_unavailable_substitution():
    data = sample()
    item = data["orders"]["#W100001"]["items"][0]
    variants = data["products"]["Desk"]["variants"]
    variants["Desk3"] = dict(variants["Desk1"], item_id="Desk3")
    assert panel._target(data["products"], item, 0) is None


ROOT = Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(), reason="requires pinned tau-bench")
def test_pinned_reference_writes_and_index_isolation():
    rows, tasks = panel.rows(ROOT), panel.tasks(ROOT)
    assert len(rows) == len(tasks) == 24
    assert {frozenset(r) for r in rows} == {frozenset(("id","domain","split","index","group"))}
    assert all(r["id"] == f"retail/pre41/{i}" and r["group"] == panel.group(t.user_id)
               for i, (r, t) in enumerate(zip(rows, tasks)))
    assert all(not t.outputs and len(t.actions)==1 for t in tasks)
    summary = panel.summary(ROOT)
    assert summary["overlap"] == 0 and sum(summary["strata"].values()) == 24
    tasks[0].actions.clear()
    assert panel.summary(ROOT) == summary
