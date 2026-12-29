"""离线检查分层、目标、标签隔离及原工具评分，不调用客户模型。"""
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dav import lattice_panel as panel


def _fixture():
    products = {}
    for i in range(80):
        pid = str(1000 + i)
        variants = {}
        for j in range(10):
            vid = str(10000 + 10*i + j)
            variants[vid] = dict(item_id=vid, price=12.5+j, available=True,
                                 options=dict(size=str(j//2), color=("red", "blue")[j % 2]))
        products[pid] = dict(product_id=pid, name="Item"+pid, variants=variants)
    return dict(products=products, users={}, orders={})


def test_crossed_design():
    assert panel.PANEL_SEED == 11471 and panel.N == 192
    assert panel.ARMS == "plain v46 local47 noask47 freeze47 clone_v47 v47".split()
    rows = panel._design()
    assert rows == panel._design() and rows != panel._design(sample_seed=11472)
    assert Counter((r["kind"], r["size"]) for r in rows) == {("modify", 2): 96, ("exchange", 2): 96}
    cells = Counter((r["kind"], r["revision"], r["partial"], r["tight"], r["second"]) for r in rows)
    assert len(cells) == 32 and set(cells.values()) == {6}
    assert all(r["alternative"] for r in rows)


def test_require_all_prior_hashes():
    assert len(panel.FROZEN) == 6
    panel._check_frozen(dict(panel.FROZEN))
    for key in panel.FROZEN:
        for bad in (dict(panel.FROZEN, **{key: "0" * 64}),
                    {k: v for k, v in panel.FROZEN.items() if k != key}):
            with pytest.raises(ValueError, match="frozen"):
                panel._check_frozen(bad)


def _validate_isolation(data, selected, prior, blocked):
    assert not set(data["users"]) & set(prior["users"])
    assert not set(data["orders"]) & set(prior["orders"])
    users = list(data["users"].values())
    for project in (lambda u: u["email"], lambda u: u["address"]["zip"],
                    lambda u: tuple(sorted(u["name"].items())), lambda u: tuple(u["payment_methods"])):
        assert len({project(u) for u in users} - {project(u) for u in prior["users"].values()}) == 192
    seen = {panel.extra._contents(o) for o in prior["orders"].values()} | {v for _, v in blocked}
    for uid, row, option in selected:
        target, spare = option[:2]
        order = data["orders"][target["order_id"]]
        keys = {panel.extra._contents(order)}
        keys.update(v for kw in (target, spare) for _, v in panel.fresh._targets(kw))
        assert not keys & seen and uid == order["user_id"] and target != spare
        seen.update(keys)


def test_three_prior_panels_excluded_without_mutation_and_single_field_revision():
    source = _fixture()
    prior, blocked, digests = panel._history(source, [], set())
    assert set(digests) == set(panel.FROZEN)
    assert len(prior["users"]) == len(prior["orders"]) == 360
    snapshot = deepcopy((prior, blocked))
    data, selected = panel._generate(source, prior, blocked)
    assert (prior, blocked) == snapshot and not source["orders"] and not source["users"]
    assert (data, selected) == panel._generate(source, prior, blocked)
    assert len(data["users"]) == len(data["orders"]) == len(selected) == 192
    _validate_isolation(data, selected, prior, blocked)
    for uid, row, option in selected:
        target, spare, pivot, field = option
        assert len(target["item_ids"]) == len(target["new_item_ids"]) == 2
        assert target["item_ids"] == spare["item_ids"]
        assert target["new_item_ids"][1-pivot] == spare["new_item_ids"][1-pivot]
        order = data["orders"][target["order_id"]]
        item = next(i for i in order["items"] if i["item_id"] == target["item_ids"][pivot])
        pool = data["products"][item["product_id"]]["variants"]
        a, b = [pool[kw["new_item_ids"][pivot]]["options"] for kw in (target, spare)]
        assert {k for k in a if a[k] != b[k]} == {field} and field == row["field"]
        text = panel.extra._instruction(data, uid, row, option, sample_seed=panel.PANEL_SEED)
        assert uid not in text and "###STOP###" not in text
        assert ("at first" in text) == row["partial"]
        assert ("first request for your approval" in text) == row["revision"]
        hidden = dict(row, tight=not row["tight"], second=not row["second"])
        assert text == panel.extra._instruction(data, uid, hidden, option, sample_seed=panel.PANEL_SEED)


def _check_environment(module, kinds):
    root = panel.ROOT
    report = module.summary(root)
    assert all(report[k] == digest for k, digest in module.FROZEN.items())
    assert report["seed"] == module.PANEL_SEED and report["synthetic"] and not report["overlap"]
    assert all(report[k] == 96 for k in panel.FACTORS)
    assert len(report["cells"]) == 16 and set(report["cells"].values()) == {12}
    assert len(report["kind_cells"]) == 16 * len(kinds)
    assert set(report["kind_cells"].values()) == {12 // len(kinds)}
    base, _ = panel.pre_panel._source(root.resolve())
    db = module.database(root)
    for key in ("users", "orders"):
        assert len(db[key]) == len(base[key]) + 192
        assert all(db[key][k] == v for k, v in base[key].items())
    assert db["products"] == base["products"]
    db["orders"].clear()
    assert panel.extra._digest(module.database(root)) == report["database_sha256"]
    first, final = module.initial(root), module.tasks(root)
    rows, labels = module.study(root, module.SPLIT)["dev"], module.labels(root)
    assert len(first) == len(final) == len(rows) == len(labels) == 192
    for r, a, b, meta in zip(rows, first, final, labels):
        assert a.instruction == b.instruction and a.user_id == b.user_id
        assert r["split"] == module.SPLIT and set(r) == {"domain", "split", "group", "index", "id"}
        assert r["group"] == panel.group(a.user_id)
        assert (a.actions[0].kwargs != b.actions[0].kwargs) == meta["revision"]
        assert len(b.actions[0].kwargs.get("item_ids", [])) == meta["size"]
    from tau_bench.envs import get_env
    env = get_env("retail", "human", "local", "train", task_index=0)
    env.tasks = final
    env.user = SimpleNamespace(reset=lambda instruction: "hello")
    env.data_load_func = lambda: module.database(root)
    for kind in kinds:
        i = next(j for j, r in enumerate(labels) if r["revision"] and r["kind"] == kind)
        for candidate, expected in ((None, 0), (first[i], 0), (final[i], 1)):
            env.reset(i)
            if candidate:
                assert not env.step(candidate.actions[0]).observation.startswith("Error")
            assert env.calculate_reward().reward == expected


@pytest.mark.skipif(not panel.ROOT.is_dir(), reason="requires pinned tau-bench")
def test_original_reward_and_reset():
    _check_environment(panel, panel.choice_panel.GOODS)
