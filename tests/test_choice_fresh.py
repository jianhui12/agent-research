"""检查新面板的全因子分层、排除和重置，不执行客户模型。"""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest

from dav import choice_fresh as fresh


def test_full_factor_design_and_conditional_balance():
    rows = fresh._design()
    fields = ("revision","partial","tight","second")
    assert rows == fresh._design() and len(rows) == 96
    cells = Counter(tuple(r[k] for k in fields) for r in rows)
    assert len(cells) == 16 and set(cells.values()) == {6}
    for kind in fresh.extra.KINDS:
        sub = [r for r in rows if r["kind"] == kind]
        assert len(sub) == 24
        assert len({tuple(r[k] for k in fields) for r in sub}) == 16
        for trio in combinations(fields, 3):
            counts = Counter(tuple(r[k] for k in trio) for r in sub)
            assert len(counts) == 8 and set(counts.values()) == {3}
        if kind != "cancel":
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


def test_exclusion_only_and_default_arguments_preserve_static_definitions():
    source = _fixture()
    base = fresh.extra
    implicit = list(base._identities(source))
    explicit = list(base._identities(source,sample_seed=base.PANEL_SEED,n=base.N,offset=0))
    assert implicit == explicit
    prior, banned, digest = fresh._excluded(source, [])
    assert len(digest) == 64 and len(prior["users"]) == 168
    assert not source["users"] and not source["orders"]
    old = deepcopy(prior)
    db, allocated = fresh._generate(source, prior, banned)
    assert old == prior and not source["users"] and not source["orders"]
    assert len(db["users"]) == len(db["orders"]) == len(allocated) == 96
    assert not set(db["users"]) & set(prior["users"])
    assert not set(db["orders"]) & set(prior["orders"])
    for f in (lambda u: u["email"], lambda u: tuple(u["name"].values()),
              lambda u: u["address"]["zip"], lambda u: tuple(u["payment_methods"])):
        assert not {f(x) for x in db["users"].values()} & {f(x) for x in prior["users"].values()}
    baskets = {base._contents(o) for o in prior["orders"].values()}
    used = set(banned)
    for uid, row, option in allocated:
        target, spare, _, _ = option
        basket = base._contents(db["orders"][target["order_id"]])
        assert basket not in baskets
        baskets.add(basket)
        keys = fresh._targets(target) | fresh._targets(spare)
        assert not keys & used
        used.update(keys)
        text = base._instruction(db,uid,row,option,sample_seed=fresh.PANEL_SEED)
        assert db["users"][uid]["email"] in text and uid not in text
        assert "###STOP###" not in text


ROOT = Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(), reason="requires pinned tau-bench")
def test_database_and_original_reward():
    report = fresh.summary(ROOT)
    base, _ = fresh.pre_panel._source(ROOT.resolve())
    db = fresh.database(ROOT)
    assert fresh.extra._digest(db) == report["database_sha256"]
    assert len(db["users"]) == len(base["users"])+96
    assert len(db["orders"]) == len(base["orders"])+96
    assert db["products"] == base["products"]
    assert report["synthetic"] and not report["overlap"]
    assert all(report[k] == 48 for k in ("partial","revision","second","tight"))
    assert len(report["cells"]) == 16 and set(report["cells"].values()) == {6}
    first, final = fresh.initial(ROOT), fresh.tasks(ROOT)
    rows, labels = fresh.study(ROOT, "fresh45")["dev"], fresh.labels(ROOT)
    assert len(first) == len(final) == len(rows) == len(labels) == 96
    for r, a, b, meta in zip(rows,first,final,labels):
        assert r["split"]=="fresh45" and set(r)=={"domain","split","group","index","id"}
        assert r["group"] == fresh.group(a.user_id) == fresh.group(b.user_id)
        assert (a.actions[0].kwargs != b.actions[0].kwargs) == meta["revision"]
    from tau_bench.envs import get_env
    env = get_env("retail","human","local","train",task_index=0)
    env.tasks = final
    env.user = SimpleNamespace(reset=lambda instruction: "hello")
    env.data_load_func = lambda: fresh.database(ROOT)
    i = next(i for i, row in enumerate(labels) if row["revision"] and row["kind"]=="exchange")
    for candidate, expected in ((None,0), (first[i],0), (final[i],1)):
        env.reset(i)
        if candidate:
            assert not env.step(candidate.actions[0]).observation.startswith("Error")
        assert env.calculate_reward().reward == expected
