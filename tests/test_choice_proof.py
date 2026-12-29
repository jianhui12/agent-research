"""检查新面板的全因子分层、排除和重置，不执行客户模型。"""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest

from dav import choice_proof as proof


def test_full_factor_design_and_conditional_balance():
    rows = proof.fresh._design(sample_seed=proof.PANEL_SEED,pair_goods=True)
    fields = ("revision","partial","tight","second")
    assert rows != proof.fresh._design() and len(rows) == 96
    assert proof.fresh._design() == proof.fresh._design(sample_seed=11451)
    cells = Counter(tuple(r[k] for k in fields) for r in rows)
    assert len(cells) == 16 and set(cells.values()) == {6}
    for kind in proof.extra.KINDS:
        sub = [r for r in rows if r["kind"] == kind]
        assert len(sub) == 24
        assert len({tuple(r[k] for k in fields) for r in sub}) == 16
        for trio in combinations(fields, 3):
            counts = Counter(tuple(r[k] for k in trio) for r in sub)
            assert len(counts) == 8 and set(counts.values()) == {3}
        if kind in proof.choice_panel.GOODS:
            assert Counter(r["size"] for r in sub) == {2:24}
        elif kind != "cancel":
            assert Counter(r["size"] for r in sub) == {1:12,2:12}


def _fixture():
    products = {}
    for i in range(80):
        pid = str(1000+i)
        variants = {}
        for j in range(10):
            vid = str(10000+10*i+j)
            variants[vid] = dict(item_id=vid, price=12.5+j, available=True,
                                 options=dict(size=str(j//2),color=("red","blue")[j%2]))
        products[pid] = dict(product_id=pid, name="Item"+pid, variants=variants)
    return dict(products=products, users={}, orders={})


def test_both_prior_definitions_must_be_preserved():
    proof._check_frozen(dict(proof.FROZEN))
    assert len(proof.FROZEN) == 4
    for key in proof.FROZEN:
        bad = dict(proof.FROZEN)
        bad[key] = "0"*64
        with pytest.raises(ValueError,match="frozen"):
            proof._check_frozen(bad)


def test_excluded_orders_and_targets_are_never_loaded():
    source = _fixture()
    prior, blocked, digests = proof._history(source, [], set())
    assert set(digests) == set(proof.FROZEN)
    assert len(prior["users"]) == len(prior["orders"]) == 264
    before = deepcopy(prior)
    data, selected = proof._generate(source, prior, blocked)
    assert source["users"] == source["orders"] == {} and prior == before
    assert len(data["users"]) == len(data["orders"]) == len(selected) == 96
    assert not set(data["users"]) & set(prior["users"])
    assert not set(data["orders"]) & set(prior["orders"])
    assert not {r["email"] for r in data["users"].values()} & {r["email"] for r in prior["users"].values()}
    old_sets = {proof.extra._contents(o) for o in prior["orders"].values()}
    used = set(blocked)
    for uid, row, option in selected:
        target, spare = option[:2]
        basket = proof.extra._contents(data["orders"][target["order_id"]])
        assert basket not in old_sets
        old_sets.add(basket)
        keys = proof.fresh._targets(target) | proof.fresh._targets(spare)
        assert not keys & used
        used.update(keys)
        text = proof.extra._instruction(data, uid, row, option, sample_seed=proof.PANEL_SEED)
        assert uid not in text and "###STOP###" not in text


ROOT = Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(), reason="requires pinned tau-bench")
def test_database_and_original_reward():
    report = proof.summary(ROOT)
    assert all(report[k] == digest for k, digest in proof.FROZEN.items())
    assert report["seed"] == 11461
    base, _ = proof.pre_panel._source(ROOT.resolve())
    db = proof.database(ROOT)
    assert proof.extra._digest(db) == report["database_sha256"]
    assert len(db["users"]) == len(base["users"])+96
    assert len(db["orders"]) == len(base["orders"])+96
    assert db["products"] == base["products"]
    assert report["synthetic"] and not report["overlap"]
    assert all(report[k] == 48 for k in ("partial","revision","second","tight"))
    assert len(report["cells"]) == 16 and set(report["cells"].values()) == {6}
    first, final = proof.initial(ROOT), proof.tasks(ROOT)
    rows, labels = proof.study(ROOT, "proof46")["dev"], proof.labels(ROOT)
    assert len(first) == len(final) == len(rows) == len(labels) == 96
    for r, a, b, meta in zip(rows,first,final,labels):
        if meta["kind"] in proof.choice_panel.GOODS:
            assert len(b.actions[0].kwargs["item_ids"])==meta["size"]==2
        assert r["split"]=="proof46" and set(r)=={"domain","split","group","index","id"}
        assert r["group"] == proof.group(a.user_id) == proof.group(b.user_id)
        assert (a.actions[0].kwargs != b.actions[0].kwargs) == meta["revision"]
    from tau_bench.envs import get_env
    env = get_env("retail","human","local","train",task_index=0)
    env.tasks = final
    env.user = SimpleNamespace(reset=lambda instruction: "hello")
    env.data_load_func = lambda: proof.database(ROOT)
    i = next(i for i, row in enumerate(labels) if row["revision"] and row["kind"]=="exchange")
    for candidate, expected in ((None,0), (first[i],0), (final[i],1)):
        env.reset(i)
        if candidate:
            assert not env.step(candidate.actions[0]).observation.startswith("Error")
        assert env.calculate_reward().reward == expected
