"""独立抽样、可观察性、冲突和双预算检查。"""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from dav import choice_panel as panel


def _fixture(size=36):
    products = {}
    for name in ("Lamp", "Chair"):
        catalog = {}
        for i, color in enumerate(("red", "green", "blue", "black")):
            vid = f"{name}_{i}"
            catalog[vid] = dict(item_id=vid, options=dict(color=color, size="small"),
                                price=50+i, available=i != 3)
        products[name] = dict(variants=catalog)
    users, orders = {}, {}
    for i in range(size):
        uid, oid = f"acct-{i}", f"#W{1000+i}"
        users[uid] = dict(orders=[oid], name=dict(first_name="Lin", last_name="Martin"),
                          email=f"guest{i}@example.com", address={"zip":"12345"},
                          payment_methods={"card":dict(source="credit_card")})
        orders[oid] = dict(order_id=oid, user_id=uid, status="pending" if i%2 else "delivered",
                           payment_history=[dict(transaction_type="payment",payment_method_id="card")],
                           items=[dict(d["variants"][name+"_0"], name=name, product_id=name)
                                  for name,d in products.items()])
    return dict(orders=orders, users=users, products=products)


def test_deterministic_matching_and_balanced_assignments():
    data = _fixture()
    frozen = deepcopy(data)
    blocked = {"acct-0", "acct-1"}
    offers = panel._eligible(data, blocked)
    assigned = panel._match(offers, 32)
    rows = panel._allocate(offers, assigned)
    assert len(set(assigned) - blocked) == 32
    assert Counter(k[0] for k in assigned.values()) == {kind:8 for kind in panel.pre_panel.TOOLS}
    assert sum(r["revision"] for r in rows.values()) == 8
    assert sum(r["partial"] for r in rows.values()) == 16
    assert Counter((r["tight"], r["second"]) for r in rows.values()) == {
        (a,b):8 for a in (False,True) for b in (False,True)}
    for uid, key in assigned.items():
        option = offers[key][uid]
        r = rows[uid]
        s = panel._instruction(data, uid, r, option)
        assert uid not in s and "###STOP###" not in s and "say yes" not in s.lower()
        assert ("leave out" in s) == r["partial"]
        assert ("for your approval" in s) == r["revision"]
        assert data["users"][uid]["email"] in s and option[0]["order_id"] in s
        assert all(vid not in s for vid in option[0].get("new_item_ids", []))
        assert s == panel._instruction(data, uid, dict(r,tight=not r["tight"],second=not r["second"]), option)
    assert data == frozen
    data["orders"] = dict(reversed(list(data["orders"].items())))
    reverse = panel._eligible(data, blocked)
    assert reverse == offers and panel._match(reverse, 32) == assigned


def test_revision_one_field_and_joint_payment():
    data = _fixture(2)
    order = data["orders"]["#W1001"]
    target, alt, i, key = panel._options(data, order, "modify", 2)
    assert i in (0,1) and key == "color"
    assert target["item_ids"] == alt["item_ids"] and target["payment_method_id"] == alt["payment_method_id"]
    assert target["new_item_ids"][1-i] == alt["new_item_ids"][1-i]
    assert {q["new_item_ids"][i][-1] for q in (target,alt)} == {"1","2"}
    method = data["users"]["acct-1"]["payment_methods"]["card"]
    method.update(source="gift_card", balance=2)
    assert panel._options(data, order, "modify", 2) is None
    assert panel._options(data, order, "modify", 1)
    method.update(balance=1)
    assert panel._options(data, order, "modify", 1) is None


def test_capacity_shortage_and_no_fake_revisions():
    data = _fixture(4)
    for order in data["orders"].values():
        order["items"] = order["items"][:1]
        order["status"] = "delivered"
    data["products"]["Lamp"]["variants"]["Lamp_2"]["available"] = False
    offers = panel._eligible(data, {"acct-0"})
    assigned = panel._match(offers)
    assert len(assigned) == 3 and set(assigned.values()) == {("ret",1)}
    assert all(not (r["revision"] or r["alternative"] or r["partial"])
               for r in panel._allocate(offers, assigned).values())
    for n in (False, -1, 129):
        with pytest.raises(ValueError, match="limit"):
            panel._match(offers, n)


ROOT = Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(), reason="requires pinned tau-bench")
def test_original_tool_references_and_label_isolation():
    report = panel.summary(ROOT)
    rows = panel.study(ROOT,"choice44")["dev"]
    initial, final, labels = panel.initial(ROOT), panel.tasks(ROOT), panel.labels(ROOT)
    assert len(rows) == len(initial) == len(final) == len(labels) == report["n"]
    assert report["n"] == min(report["eligible_accounts"],panel.LIMIT)
    assert report["overlap"] == 0 and len({r["group"] for r in rows}) == len(rows)
    for i, (row, a, b, m) in enumerate(zip(rows,initial,final,labels)):
        assert set(row) == {"domain","split","group","index","id"} and row["index"] == i
        assert row["group"] == panel.group(a.user_id) == panel.group(b.user_id)
        assert a.instruction == b.instruction and len(a.actions)==len(b.actions)==1
        assert a.actions[0].name == b.actions[0].name == panel.pre_panel.TOOLS[m["kind"]]
        assert (a.actions[0].kwargs != b.actions[0].kwargs) == m["revision"]
        assert m["alternative"] or not (m["revision"] or m["partial"])
    final[0].actions.clear()
    labels[0].clear()
    assert panel.tasks(ROOT)[0].actions and panel.labels(ROOT)[0]
