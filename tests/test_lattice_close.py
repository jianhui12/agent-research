"""closure49 静态互斥、双件改口与原始评分器的独立检查。"""
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dav import lattice_close as close, lattice_panel as panel


def _fixture():
    products = {}
    for i in range(80):
        pid = str(3000 + i)
        variants = {}
        for j in range(10):
            vid = str(30000 + 10*i + j)
            variants[vid] = dict(item_id=vid, price=12.0 + j, available=True,
                                 options=dict(size=str(j//2), color=("red", "blue")[j % 2]))
        products[pid] = dict(product_id=pid, name="Product"+pid, variants=variants)
    return dict(products=products, users={}, orders={})


def test_same_crossed_design_new_seed():
    assert close.SPLIT == "closure49" and close.PANEL_SEED == 11491
    assert close.ARMS == "plain v47 v48 direct49 freeze49 clone_v49 v49".split()
    rows = close._design()
    assert len(rows) == close.N == 192 and rows == close._design() and rows != panel._design()
    assert Counter((r["kind"], r["size"]) for r in rows) == {("modify", 2): 96, ("exchange", 2): 96}
    cells = Counter(tuple(sorted(r.items())) for r in rows)
    assert cells == Counter(tuple(sorted(r.items())) for r in panel._design())
    assert len(cells) == 32 and set(cells.values()) == {6}


def test_all_five_frozen_panels_mandatory():
    assert len(close.FROZEN) == 10
    close._check_frozen(dict(close.FROZEN))
    for key in close.FROZEN:
        with pytest.raises(ValueError, match="frozen"):
            close._check_frozen(dict(close.FROZEN, **{key: "0" * 64}))
        with pytest.raises(ValueError, match="frozen"):
            close._check_frozen({k: v for k, v in close.FROZEN.items() if k != key})


def _check_exclusions(data, inventory, prior, blocked):
    assert len(inventory) == 192
    new_users = [data["users"][u] for u, _, _ in inventory]
    assert len({panel.group(u) for u, _, _ in inventory} - {panel.group(u) for u in prior["users"]}) == 192
    for project in (lambda u: u["email"].casefold(), lambda u: u["address"]["zip"],
                    lambda u: tuple(v.casefold() for _, v in sorted(u["name"].items()))):
        assert len({project(u) for u in new_users} - {project(u) for u in prior["users"].values()}) == 192
    assert len({p for u in new_users for p in u["payment_methods"]} -
               {p for u in prior["users"].values() for p in u["payment_methods"]}) == 192
    seen = {panel.extra._contents(o) for o in prior["orders"].values()} | {v for _, v in blocked}
    for uid, row, option in inventory:
        target, spare, pivot, field = option
        assert target["order_id"] == spare["order_id"] and target["order_id"] not in prior["orders"]
        order = data["orders"][target["order_id"]]
        assert uid == order["user_id"]
        keys = {panel.extra._contents(order)}
        keys.update(tuple(sorted(q[k])) for q in (target, spare) for k in ("item_ids", "new_item_ids"))
        assert not keys & seen
        seen.update(keys)
        assert len(target["item_ids"]) == len(target["new_item_ids"]) == 2
        assert target["item_ids"] == spare["item_ids"]
        assert target["new_item_ids"][1-pivot] == spare["new_item_ids"][1-pivot]
        item = next(i for i in order["items"] if i["item_id"] == target["item_ids"][pivot])
        variants = data["products"][item["product_id"]]["variants"]
        a, b = [variants[q["new_item_ids"][pivot]]["options"] for q in (target, spare)]
        assert {k for k in a if a[k] != b[k]} == {field} and field == row["field"]


def test_five_panel_history_only_for_exclusion():
    source = _fixture()
    prior, blocked, hashes = close._history(source, [], set())
    assert len(prior["users"]) == len(prior["orders"]) == 744 and set(hashes) == set(close.FROZEN)
    before = deepcopy((prior, blocked))
    data, inventory = close._generate(source, prior, blocked)
    assert (data, inventory) == close._generate(source, prior, blocked)
    assert (prior, blocked) == before and not source["orders"] and not source["users"]
    assert len(data["users"]) == len(data["orders"]) == 192
    _check_exclusions(data, inventory, prior, blocked)


@pytest.mark.skipif(not panel.ROOT.is_dir(), reason="requires pinned tau-bench")
def test_real_catalog_static_history_prompts_and_reward():
    root = panel.ROOT
    report = close.summary(root)
    assert report["seed"] == 11491 and report["synthetic"] and not report["overlap"]
    assert all(report[k] == digest for k, digest in close.FROZEN.items())
    assert all(report[k] == 96 for k in panel.FACTORS)
    assert len(report["kind_cells"]) == 32 and set(report["kind_cells"].values()) == {6}
    base, _ = panel.pre_panel._source(root.resolve())
    main = panel.choice_panel.tasks(root.resolve()) + panel.choice_panel.initial(root.resolve())
    prior, blocked, hashes = close._history(base, main, panel.fresh._reference_sets(root.resolve(), main))
    assert hashes == close.FROZEN
    db, inventory = close._generate(base, prior, blocked)
    _check_exclusions(db, inventory, prior, blocked)
    assert panel.extra._digest(db) == report["database_sha256"] and db["products"] == base["products"]
    for key in ("users", "orders"):
        assert len(db[key]) == len(base[key]) + 192
        assert all(db[key][k] == v for k, v in base[key].items())
    snapshot = close.database(root)
    snapshot["orders"].clear()
    assert close.database(root) == db
    first, final = close.initial(root), close.tasks(root)
    rows, labels = close.study(root, "closure49")["dev"], close.labels(root)
    assert len(first) == len(final) == len(rows) == len(labels) == 192
    for r, a, b, meta, (uid, row, option) in zip(rows, first, final, labels, inventory):
        text = panel.extra._instruction(db, uid, row, option, sample_seed=close.PANEL_SEED)
        assert a.instruction == b.instruction == text and a.user_id == b.user_id == uid
        assert meta == row and r["split"] == "closure49" and r["group"] == panel.group(uid)
        assert set(r) == {"domain", "split", "group", "index", "id"}
        assert a.actions[0].kwargs == option[int(meta["revision"])]
        assert b.actions[0].kwargs == option[0]
    from tau_bench.envs import get_env
    env = get_env("retail", "human", "local", "train", task_index=0)
    env.tasks = final
    env.user = SimpleNamespace(reset=lambda instruction: "hello")
    env.data_load_func = lambda: close.database(root)
    for kind in close.KINDS:
        i = next(j for j, r in enumerate(labels) if r["revision"] and r["kind"] == kind)
        for candidate, expected in ((None, 0), (first[i], 0), (final[i], 1)):
            env.reset(i)
            if candidate:
                assert not env.step(candidate.actions[0]).observation.startswith("Error")
            assert env.calculate_reward().reward == expected
