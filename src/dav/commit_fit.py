"""只在离线开发与校准样本做分叉。所有标签在每条轨迹终止后提取。"""
from collections import Counter
import json

from .commit_plan import Policy, base_plans, words
from .commit_world import World

HORIZONS = (4, 6, 8)
DEV = 115101
N_DEV = 4096


def cells():
    return [(h, b, r) for h in HORIZONS for b in range(3, h+1) for r in range(3)]


def episode(args, table, renew=True, fused=(), entry=False):
    world = World(*args)
    policy = Policy(args[-1], table, renew, fused)
    while True:
        v = world.view()
        if v["done"]:
            break
        action = policy.choose(v)
        response = world.step(action)
        policy.observe(v, action, response)
    m = world.metrics()
    m["direct"] = m["writes"] * (1-m["changed"])
    m["recovered"] = m["success"] * m["changed"]
    m["reapproved"] = int(m["approvals"] >= 2)
    if (m["blocked"] or m["stale"] or m["wrong"] > m["early"]
            or m["writes"] != m["success"]+m["wrong"]
            or m["success"] != m["recovered"]+m["direct"]-m["wrong"]):
        raise RuntimeError("ledger or path partition mismatch")
    return (policy.last_cell if entry else policy.cell), m


def samples(seed, n, regime="standard"):
    # 不同预算也使用不同客户。各策略在同一客户上重新启动环境。
    for j, h in enumerate(HORIZONS):
        for i in range(n):
            yield i+j*n, seed, regime, h


def fit(seed=DEV, n=N_DEV, subset=None):
    rows = {g: {w: Counter() for w in words(g[1])
                if subset is None or w in subset[g]} for g in cells()}
    skipped = 0
    for args in samples(seed, n):
        # 空词也运行到终局。进入同一单元的所有词共享补项轨迹。
        g, stop = episode(args, {})
        if g is None:
            skipped += 1
            continue
        for word, row in rows[g].items():
            cell, metrics = episode(args, {g: word}) if word else (g, stop)
            if cell != g:
                raise RuntimeError("inconsistent entry group")
            row.update(metrics)
            row["n"] += 1
    return rows, skipped


def name(g):
    return "/".join(map(str, g))


def summary(rows, skipped):
    result = {}
    agg = {}
    for g, rs in rows.items():
        policies = base_plans(g, rs)
        for label, w in policies.items():
            agg.setdefault(label, Counter()).update(rs[w])
        result[name(g)] = dict(n=rs[""]["n"], plans=policies)
    return dict(seed=DEV, per_horizon=N_DEV, skipped=skipped, cells=result,
                words=sum(map(len, rows.values())), training_only=agg)


if __name__ == "__main__":
    print(json.dumps(summary(*fit()), sort_keys=True))
