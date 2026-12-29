"""四类业务独立面板，固定历史摘要并检验三选二退货。"""
from collections import Counter
from types import SimpleNamespace

import pytest

from dav import lattice_field as field, lattice_panel as panel


def _fixture():
    products = {}
    for i in range(80):
        pid = str(2000 + i)
        variants = {}
        for j in range(10):
            vid = str(20000 + 10*i + j)
            variants[vid] = dict(item_id=vid, price=11.5+j, available=True,
                                 options=dict(size=str(j//2), color=("green", "blue")[j % 2]))
        products[pid] = dict(product_id=pid, name="Product"+pid, variants=variants)
    return dict(products=products, users={}, orders={})


def test_all_operations_balanced():
    rows = field._design()
    assert field.PANEL_SEED == 11481 and field.N == len(rows) == 192
    assert rows == field._design()
    assert Counter((r["kind"], r["size"]) for r in rows) == {
        ("modify", 2): 48, ("exchange", 2): 48, ("cancel", 0): 48, ("ret", 2): 48}
    cells = Counter((r["kind"], r["revision"], r["partial"], r["tight"], r["second"]) for r in rows)
    assert len(cells) == 64 and set(cells.values()) == {3}


def test_lattice47_digests_are_mandatory():
    assert len(field.FROZEN) == 8
    field._check_frozen(dict(field.FROZEN))
    for key in field.FROZEN:
        with pytest.raises(ValueError, match="frozen"):
            field._check_frozen(dict(field.FROZEN, **{key: "0" * 64}))
        with pytest.raises(ValueError, match="frozen"):
            field._check_frozen({k: v for k, v in field.FROZEN.items() if k != key})


def test_no_account_basket_or_role_overlap_and_return_replacement():
    source = _fixture()
    prior, blocked, hashes = field._history(source, [], set())
    assert len(prior["users"]) == len(prior["orders"]) == 552
    assert set(hashes) == set(field.FROZEN)
    data, selected = field._generate(source, prior, blocked)
    assert not source["users"] and not source["orders"]
    assert (data, selected) == field._generate(source, prior, blocked)
    assert len(data["users"]) == len(data["orders"]) == len(selected) == 192
    assert not set(data["users"]) & set(prior["users"])
    assert not set(data["orders"]) & set(prior["orders"])
    for project in (lambda u: u["email"], lambda u: u["address"]["zip"],
                    lambda u: tuple(sorted(u["name"].items())), lambda u: tuple(u["payment_methods"])):
        assert len({project(u) for u in data["users"].values()} -
                   {project(u) for u in prior["users"].values()}) == 192
    seen = {panel.extra._contents(o) for o in prior["orders"].values()} | {v for _, v in blocked}
    for uid, row, option in selected:
        target, spare = option[:2]
        order = data["orders"][target["order_id"]]
        keys = {panel.extra._contents(order)}
        keys.update(v for kw in (target, spare) for _, v in panel.fresh._targets(kw))
        assert not keys & seen and uid == order["user_id"] and target != spare
        seen.update(keys)
        if row["kind"] == "ret":
            a, b = set(target["item_ids"]), set(spare["item_ids"])
            assert len(a) == len(b) == 2 and len(a & b) == 1
            assert len(order["items"]) == 3 and a | b == set(panel.extra._contents(order))
            assert target["payment_method_id"] == spare["payment_method_id"]
            text = panel.extra._instruction(data, uid, row, option, sample_seed=field.PANEL_SEED)
            assert ("update the return" in text) == row["revision"]
            assert ("at first" in text) == row["partial"]


@pytest.mark.skipif(not panel.ROOT.is_dir(), reason="requires pinned tau-bench")
def test_disjoint_from_lattice47_and_original_reward():
    root = panel.ROOT
    report = field.summary(root)
    assert all(report[k] == digest for k, digest in field.FROZEN.items())
    assert report["seed"] == 11481 and report["synthetic"] and not report["overlap"]
    assert all(report[k] == 96 for k in panel.FACTORS)
    assert len(report["kind_cells"]) == 64 and set(report["kind_cells"].values()) == {3}
    first, final = field.initial(root), field.tasks(root)
    rows, labels = field.study(root, field.SPLIT)["dev"], field.labels(root)
    assert len(first) == len(final) == len(rows) == len(labels) == 192
    assert not {r["group"] for r in rows} & {r["group"] for r in panel.rows(root)}
    base, _ = panel.pre_panel._source(root.resolve())
    db = field.database(root)
    assert db["products"] == base["products"]
    for key in ("users", "orders"):
        assert len(db[key]) == len(base[key]) + 192
        assert all(db[key][k] == v for k, v in base[key].items())
    db["users"].clear()
    assert panel.extra._digest(field.database(root)) == report["database_sha256"]
    for r, a, b, meta in zip(rows, first, final, labels):
        assert a.instruction == b.instruction and a.user_id == b.user_id
        assert r["split"] == "field48" and set(r) == {"domain", "split", "group", "index", "id"}
        assert r["group"] == panel.group(a.user_id)
        assert (a.actions[0].kwargs != b.actions[0].kwargs) == meta["revision"]
        for t in (a, b):
            assert len(t.actions[0].kwargs.get("item_ids", [])) == meta["size"]
    from tau_bench.envs import get_env
    env = get_env("retail", "human", "local", "train", task_index=0)
    env.tasks = final
    env.user = SimpleNamespace(reset=lambda instruction: "hello")
    env.data_load_func = lambda: field.database(root)
    for kind in field.KINDS:
        i = next(j for j, r in enumerate(labels) if r["revision"] and r["kind"] == kind)
        for candidate, expected in ((None, 0), (first[i], 0), (final[i], 1)):
            env.reset(i)
            if candidate:
                assert not env.step(candidate.actions[0]).observation.startswith("Error")
            assert env.calculate_reward().reward == expected
