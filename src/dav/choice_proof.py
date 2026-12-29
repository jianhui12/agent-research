"""proof46 只重建排除清单。旧面板的静态摘要须与冻结版本一致。"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

from . import choice_extra as extra, choice_fresh as fresh, choice_panel, pre_panel
from .op_sample import group


PANEL_SEED = 11461
N = 96
ARMS = "plain v44 v45 fixed46 short46 freeze46 clone_v46 v46".split()
FROZEN = dict(
    extra44_sha256="6bb8aee1bf3b697e7d8176f95abe0b1bee6c923e5140c44fd6d937840566494b",
    extra44_database_sha256="022afaaf1c30b2cfdb40f3e63f01c596b2f97c31a0536f8927ee66252f2ff9ac",
    fresh45_sha256="7bee9c24426df043447f7f5b85fdbf5fee4a9240de79a247fcac61221c559d6e",
    fresh45_database_sha256="bf22a987c47f24c31106f945f08d6ad3f86ed2c821a206d01cb232d0dab82c7a",
)


def _history(source, main, references):
    # 只依赖原先生成器和需要排除的静态定义，不读取交互成绩。
    prior, used, task_hash = fresh._excluded(source, main)
    used.update(references)
    second, inventory = fresh._generate(source, prior, used)
    payload = []
    for uid, row, option in inventory:
        target, spare = option[:2]
        used.update(fresh._targets(target) | fresh._targets(spare))
        text = extra._instruction(second, uid, row, option, sample_seed=fresh.PANEL_SEED)
        payload.append([uid, text, pre_panel.TOOLS[row["kind"]], target, spare, row, []])
    hashes = dict(extra44_sha256=task_hash, extra44_database_sha256=extra._digest(prior),
                  fresh45_sha256=extra._digest(payload), fresh45_database_sha256=extra._digest(second))
    excluded = dict(source)
    for key in ("users", "orders"):
        excluded[key] = {**prior[key], **second[key]}
        if len(excluded[key]) != len(source[key]) + extra.N + fresh.N:
            raise ValueError("past synthetic panels overlap")
    return excluded, used, hashes


def _check_frozen(hashes):
    if hashes != FROZEN:
        raise ValueError("extra44/fresh45 frozen definitions changed")


def _generate(source, excluded, used):
    return fresh._generate(source, excluded, used, sample_seed=PANEL_SEED, offset=extra.N+fresh.N,
                           pair_goods=True)


@lru_cache(maxsize=2)
def _panel(root):
    source, _ = pre_panel._source(root)
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.types import Task
    main = choice_panel.tasks(root) + choice_panel.initial(root)
    excluded, used, hashes = _history(source, main, fresh._reference_sets(root, main))
    _check_frozen(hashes)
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
                  database_sha256=extra._digest(data), **hashes,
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
    return [dict(domain="retail", split="proof46", index=i, id=f"retail/proof46/{i}",
                 group=group(t.user_id)) for i, t in enumerate(tasks(root))]


def study(root, name):
    if name != "proof46" or Path(root).resolve() != Path("results/external_tau_59a200c").resolve():
        raise ValueError("unknown proof46 panel")
    smoke = choice_panel.study(root, "choice44")["smoke"]
    dev = rows(root)
    if len({x["group"] for x in smoke + dev}) != N + 1:
        raise ValueError("proof46 smoke overlap")
    return dict(smoke=smoke, dev=dev)


if __name__ == "__main__":
    print(json.dumps(summary(Path("results/external_tau_59a200c")), sort_keys=True))
