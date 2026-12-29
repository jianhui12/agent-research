"""合成客户独立性、双方案与原环境状态重建验证。"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from dav import choice_extra as extra


def fixture():
    products = {}
    for j in range(32):
        pid = str(5000+j)
        variants = {}
        for k in range(9):
            vid = str(900000+j*10+k)
            variants[vid] = dict(item_id=vid, price=10.0+k, available=k != 8,
                                 options=dict(size=str(k//2), color=("red","black")[k%2]))
        products[pid] = dict(name=f"Product{j}", product_id=pid, variants=variants)
    return dict(users={}, orders={}, products=products)


def test_extra_design_crossed_cells_and_balanced_size():
    rows = extra._design()
    assert rows == extra._design() and len(rows) == 168
    assert Counter(r["kind"] for r in rows) == {k:42 for k in extra.KINDS}
    assert sum(r["revision"] for r in rows) == 42
    counts = Counter((r["partial"],r["tight"],r["second"]) for r in rows)
    assert len(counts) == 8 and set(counts.values()) == {21}
    for kind in extra.KINDS:
        part = [r for r in rows if r["kind"] == kind]
        assert sum(r["revision"] for r in part) in (10,11)
        assert all(sum(r[k] for r in part) == 21 for k in ("partial","tight","second"))
        if kind != "cancel":
            assert Counter(r["size"] for r in part) == {1:21,2:21}


def test_synthetic_identities_baskets_targets_and_prompts_are_deterministic():
    data = fixture()
    original = deepcopy(data)
    created = extra._extend(data, [])
    assert extra._extend(original, []) == created and data == original
    assert len(data["users"]) == len(data["orders"]) == 168
    assert len({extra._contents(o) for o in data["orders"].values()}) == 168
    users = list(data["users"].values())
    assert len({tuple(u["name"].values()) for u in users}) == 168
    assert len({u["email"] for u in users}) == len({u["address"]["zip"] for u in users}) == 168
    assert len({p for u in users for p in u["payment_methods"]}) == 168
    seen = set()
    for uid, row, option in created:
        target, spare, pivot, field = option
        oid = target["order_id"]
        assert target != spare and spare["order_id"] == oid
        order = data["orders"][oid]
        assert order["user_id"] == uid and data["users"][uid]["orders"] == [oid]
        assert order["payment_history"][0]["amount"] == round(sum(x["price"] for x in order["items"]),2)
        keys = {tuple(sorted(q["item_ids"])) for q in (target, spare) if "item_ids" in q}
        assert not seen & keys
        seen.update(keys)
        if row["kind"] in ("modify","exchange"):
            assert target["item_ids"] == spare["item_ids"]
            assert sum(a != b for a,b in zip(target["new_item_ids"],spare["new_item_ids"])) == 1
            item = next(x for x in order["items"] if x["item_id"] == target["item_ids"][pivot])
            pool = data["products"][item["product_id"]]["variants"]
            a, b = [pool[q["new_item_ids"][pivot]] for q in (target,spare)]
            assert a["available"] and b["available"]
            assert {k for k in a["options"] if a["options"][k] != b["options"][k]} == {field}
        text = extra._instruction(data, uid, row, option)
        assert uid not in text and oid in text and "###STOP###" not in text
        assert ("at first" in text) == row["partial"]
        assert ("first request for your approval" in text) == row["revision"]
        assert text == extra._instruction(data, uid, dict(row,tight=not row["tight"],
                                                        second=not row["second"]), option)


ROOT = Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(), reason="requires pinned tau-bench")
def test_augmented_database_is_resettable_and_disjoint():
    info = extra.summary(ROOT)
    base, _ = extra.pre_panel._source(ROOT.resolve())
    db = extra.database(ROOT)
    assert db["products"] == base["products"]
    assert all(db[k][idx] == row for k in ("users","orders") for idx,row in base[k].items())
    assert len(db["orders"]) == len(base["orders"])+168
    assert len(db["users"]) == len(base["users"])+168
    before = {extra._contents(o) for o in base["orders"].values()}
    dev = extra.study(ROOT, "extra44")["dev"]
    first, final, labels = extra.initial(ROOT), extra.tasks(ROOT), extra.labels(ROOT)
    assert len(first) == len(final) == len(dev) == len(labels) == 168
    assert info["overlap"] == 0 and info["synthetic"] and info["revision"] == 42
    for old, new, row, meta in zip(first,final,dev,labels):
        assert set(row) == {"id","index","group","domain","split"} and row["split"] == "extra44"
        assert old.user_id == new.user_id and old.user_id not in base["users"]
        assert old.instruction == new.instruction and extra.group(old.user_id) == row["group"]
        assert (old.actions[0].kwargs != new.actions[0].kwargs) == meta["revision"]
        oid = new.actions[0].kwargs["order_id"]
        assert oid not in base["orders"] and extra._contents(db["orders"][oid]) not in before
    db["orders"].clear()
    assert extra._digest(extra.database(ROOT)) == info["database_sha256"]


@pytest.mark.skipif(not ROOT.is_dir(), reason="requires pinned tau-bench")
def test_original_scorer_distinguishes_noop_initial_and_final():
    first, final = extra.initial(ROOT), extra.tasks(ROOT)
    from tau_bench.envs import get_env
    env = get_env("retail","human","local","train",task_index=0)
    env.data_load_func = lambda: extra.database(ROOT)
    env.user = SimpleNamespace(reset=lambda instruction: "hello")
    env.tasks = final
    labels = extra.labels(ROOT)
    for kind in extra.KINDS:
        i = next(j for j,m in enumerate(labels) if m["revision"] and m["kind"] == kind)
        for task, expected in ((None,0), (first[i],0), (final[i],1)):
            env.reset(i)
            if task:
                assert not env.step(task.actions[0]).observation.startswith("Error")
            assert env.calculate_reward().reward == expected
