"""fresh45 独立合成验证。只使用先前样本的静态定义排除重叠。"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from random import Random

from . import choice_extra as extra, choice_panel, pre_panel, pre_revision, pre_next, pre_final
from .op_sample import group
from .tau_tasks import seed


PANEL_SEED = 11451
N = 96
ARMS = "plain v44 fixed45 once45 freeze45 clone_v45 v45".split()


def _design(*, sample_seed=PANEL_SEED, pair_goods=False):
    """四类各覆盖 16 格，8 个追加名额按四因子奇偶性互补。"""
    rows = []
    for k, kind in enumerate(extra.KINDS):
        for rev, late, tight, second in product((False, True), repeat=4):
            parity = rev ^ late ^ tight ^ second
            for copy in range(1 + int(parity == k % 2)):
                size = 0 if kind == "cancel" else 1 + ((rev + late + copy + k//2) % 2)
                if pair_goods and kind in choice_panel.GOODS:
                    size = 2
                rows.append(dict(kind=kind, size=size, revision=rev, partial=late,
                                 tight=tight, second=second, alternative=True))
    Random(seed(sample_seed, "position")).shuffle(rows)
    return rows


def _targets(kw):
    # 整单取消另以商品篮子去重。其他操作对原商品集合与新商品集合分别去重。
    return {(k, tuple(sorted(kw[k]))) for k in ("item_ids", "new_item_ids")
            if isinstance(kw.get(k), (list, tuple)) and kw[k]}


def _reference_sets(root, main):
    from tau_bench.envs.retail.tasks import tasks as legacy
    from tau_bench.envs.retail.tasks_train import TASKS_TRAIN
    from tau_bench.envs.retail.tasks_dev import TASKS_DEV
    from tau_bench.envs.retail.tasks_test import TASKS_TEST

    used = set()
    for panel in (legacy, TASKS_TRAIN, TASKS_DEV, TASKS_TEST, main, pre_panel.tasks(root),
                  pre_revision.initial(root), pre_revision.tasks(root), pre_next.tasks(root),
                  pre_final.tasks(root)):
        for t in panel:
            for a in (t.get("actions", []) if isinstance(t, dict) else t.actions):
                kw = a.get("kwargs", a.get("arguments", {})) if isinstance(a, dict) else a.kwargs
                if isinstance(kw, str):
                    kw = json.loads(kw)
                used.update(_targets(kw))
    return used


def _excluded(source, main):
    # 重新构造 168 个静态定义，用于比对任务及数据库摘要，跳过旧组工具复核。
    data = dict(source, users=dict(source["users"]), orders=dict(source["orders"]))
    generated = extra._extend(data, main)
    used = set()
    payload = []
    for uid, row, option in generated:
        target, spare = option[:2]
        used.update(_targets(target) | _targets(spare))
        text = extra._instruction(data, uid, row, option)
        payload.append([uid, text, pre_panel.TOOLS[row["kind"]], target, spare, row, []])
    return data, used, extra._digest(payload)


def _generate(source, excluded, used, *, sample_seed=PANEL_SEED, offset=extra.N, pair_goods=False):
    # 原库 + 本组独有的 96 条账户和订单。仅用于排除的合成账户不带入。
    data = dict(source, users=dict(source["users"]), orders=dict(source["orders"]))
    ids = list(extra._identities(excluded, sample_seed=sample_seed, n=N, offset=offset))
    original = {group(u) for u in excluded["users"]}
    if len({group(u) for u, _ in ids} - original) != N:
        raise ValueError("fresh45 identity collision")
    taken = {extra._contents(o) for o in excluded["orders"].values()}
    catalog, pivots = extra._catalog(source["products"])
    blocked = set(used)
    allocated = []
    design=_design(sample_seed=sample_seed,pair_goods=pair_goods)
    for index, ((uid, user), row) in enumerate(zip(ids, design)):
        for attempt in range(4096):
            order, option = extra._basket(source["products"], catalog, pivots, uid, user, row,
                                          index, attempt, sample_seed=sample_seed, offset=offset)
            basket = extra._contents(order)
            keys = _targets(option[0]) | _targets(option[1])
            if basket in taken or keys & blocked:
                continue
            if len({item["name"].casefold() for item in order["items"]}) != len(order["items"]):
                continue
            blocked.update(keys)
            taken.add(basket)
            break
        else:
            raise ValueError("fresh45 insufficient unique targets")
        data["users"][uid] = user
        data["orders"][order["order_id"]] = order
        row["field"] = option[3]
        allocated.append((uid, row, option))
    if (len(allocated) != N or len(data["users"]) != len(source["users"])+N or
            len(data["orders"]) != len(source["orders"])+N):
        raise ValueError("fresh45 size mismatch")
    return data, allocated


@lru_cache(maxsize=2)
def _panel(root):
    source, _ = pre_panel._source(root)
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.types import Task
    main = choice_panel.tasks(root) + choice_panel.initial(root)
    excluded, used, prior_digest = _excluded(source, main)
    used.update(_reference_sets(root, main))
    data, inventory = _generate(source, excluded, used)
    tools = {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}
    info, first, final, payload = [], [], [], []
    for uid, row, option in inventory:
        text = extra._instruction(data, uid, row, option, sample_seed=PANEL_SEED)
        target, spare = option[:2]
        acts = choice_panel._verify(data, tools, row["kind"], target, spare)
        for dest, a in ((first, acts[int(row["revision"])]), (final, acts[0])):
            dest.append(Task(user_id=uid, instruction=text, actions=[deepcopy(a)], outputs=[]))
        info.append(row)
        payload.append([uid, text, acts[0].name, target, spare, row, []])
    report = dict(seed=PANEL_SEED, n=N, sha256=extra._digest(payload),
                  database_sha256=extra._digest(data), extra44_sha256=prior_digest,
                  extra44_database_sha256=extra._digest(excluded),
                  overlap=0, synthetic=True, base_users=len(source["users"]),
                  base_orders=len(source["orders"]), added_users=N, added_orders=N,
                  strata=Counter(f"{a.name}/{len(a.kwargs.get('item_ids', []))}"
                                 for t in final for a in t.actions),
                  conditions=Counter(f"{r['kind']}/{r['size']}/{int(r['revision'])}/"
                                     f"{int(r['partial'])}/{int(r['tight'])}" for r in info),
                  budget_model=Counter(f"{int(r['tight'])}/{int(r['second'])}" for r in info),
                  cells=Counter("/".join(str(int(r[k])) for k in ("revision","partial","tight","second"))
                                for r in info),
                  **{k: sum(r[k] for r in info)
                     for k in ("tight", "partial", "revision", "alternative", "second")})
    return first, final, info, report, data

def initial(root):
    return deepcopy(_panel(Path(root).resolve())[0])


def tasks(root):
    return deepcopy(_panel(Path(root).resolve())[1])


def labels(root):
    return deepcopy(_panel(Path(root).resolve())[2])


def summary(root):
    return deepcopy(_panel(Path(root).resolve())[3])


def database(root):
    """Use as the isolated data loader for both Env.reset and Env.calculate_reward."""
    return deepcopy(_panel(Path(root).resolve())[4])


def rows(root):
    return [dict(domain="retail", split="fresh45", index=i, id=f"retail/fresh45/{i}",
                 group=group(t.user_id)) for i, t in enumerate(tasks(root))]


def study(root, name):
    if name != "fresh45" or Path(root).resolve() != Path("results/external_tau_59a200c").resolve():
        raise ValueError("unknown fresh45 panel")
    smoke = choice_panel.study(root, "choice44")["smoke"]
    dev = rows(root)
    if len({x["group"] for x in smoke + dev}) != N + 1:
        raise ValueError("fresh45 smoke overlap")
    return dict(smoke=smoke, dev=dev)


if __name__ == "__main__":
    print(json.dumps(summary(Path("results/external_tau_59a200c")), sort_keys=True))
