"""复核 v0.11.30 开发批次，仅输出用户级配对汇总。"""
import json
from collections import Counter
from math import comb
from pathlib import Path
from random import Random
import re
import sys

import numpy as np

from .suffix_sample import PANEL_SEED, splits
from .tau_tasks import WRITES, seed
from .tx_audit import forks, replay
from .tx_trial import SEED, digest


def exact(win, loss):
    """双侧精确 McNemar 检验。无不一致对时 p=1，不代表等效。"""
    n = win + loss
    return min(1., 2 * sum(comb(n, k) for k in range(min(win, loss) + 1)) / 2**n)


def writes(e):
    # 与 tx_audit.forks 一致，按时间顺序比较实际派发的工具及参数，包含工具报错。
    return [a for role, a in e["hist"] if role == "agent" and a["name"] in WRITES]


def check_calls(e, arm, seen):
    """按执行次序查同一客户的共享表。独立分叉后只能新发，不得命中表或磁盘。"""
    mark = None
    used = 0
    for j, (kind, prev, payload, state) in enumerate(e["nodes"]):
        if kind == "action":
            continue
        if kind == "independent":
            if mark is not None or not arm.startswith("fresh_") or payload != digest(arm):
                raise ValueError("独立续跑标记无效")
            mark = (j, used)
            continue
        if used == len(e["calls"]):
            # Branch 在检查时限之前写节点，超时的最后一个节点可能未派发。
            if e["reason"] == "timeout" and j == len(e["nodes"]) - 1:
                break
            raise ValueError("请求节点缺少调用记录")
        c = e["calls"][used]
        used += 1
        if c["cached"] or c["role"] != kind or digest(c["request"]) != payload:
            raise ValueError("调用缓存或请求摘要不符")
        key = (prev, kind, payload)
        value = (c["answer"], c["seconds"], c["model"], c["seed"])
        if c["shared"] != (key in seen) or seen.setdefault(key, value) != value:
            raise ValueError("树内共享输出或计费不一致")
        if mark is not None and c["shared"]:
            raise ValueError("独立续跑复用了模型输出")
    if used != len(e["calls"]):
        raise ValueError("存在无节点的调用")
    return mark


def verify(rows, arms):
    target = arms[-1]
    fresh = [a for a in arms if a.startswith("fresh_")]
    if fresh and (len(fresh) != 2 or any(not a.endswith("_" + target) for a in fresh)):
        raise ValueError("需要目标策略的两份独立续跑")
    live = shared = clones = regenerated = 0
    any_fork = matched = with_calls = diff_y = diff_w = 0
    for r in rows:
        order = list(arms)
        Random(seed(SEED, r["id"], "order")).shuffle(order)
        if order != r["order"]:
            raise ValueError("执行顺序与种子不符")
        seen, marks = {}, {}
        base = r["arms"][target]
        for arm in order:
            e = r["arms"][arm]
            mark = check_calls(e, arm, seen)
            if mark is not None:
                marks[arm] = mark
                regenerated += len(e["calls"]) - mark[1]
            if arm.startswith("clone_"):
                original = r["arms"][arm[6:]]
                if any(e[k] != original[k] for k in ("y", "s", "reason", "review", "path", "hist")):
                    raise ValueError("同策略共享重放不一致")
                clones += 1
            shared += sum(c["shared"] for c in e["calls"])
        live += len(seen)
        if not marks:
            continue
        any_fork += 1
        if len(marks) != 2 or len(set(marks.values())) != 1:
            continue
        j, n = next(iter(marks.values()))
        triple = [base] + [r["arms"][a] for a in fresh]
        # 两个分叉标记和原策略下一节点须具有同一前缀、状态、内部记忆与剩余预算。
        if len(base["nodes"]) <= j or not base["nodes"][j][3]:
            continue
        if any(e["nodes"][:j] != base["nodes"][:j] or
               e["nodes"][j][1::2] != base["nodes"][j][1::2] for e in triple[1:]):
            continue
        matched += 1
        with_calls += int(all(len(e["calls"]) > n for e in triple))
        diff_y += int(any(e["y"] != base["y"] for e in triple[1:]))
        diff_w += int(any(writes(e) != writes(base) for e in triple[1:]))
    audit = dict(live=live, shared=shared, cached=0, clone_equal=clones)
    if fresh:
        # 以实际三路共前缀分叉用户为分母。重复不增加 n，未分叉时比率未定义。
        audit["aa"] = dict(any_fork=any_fork, matched=matched, all_called=with_calls,
                           fresh_calls=regenerated, changed_y=diff_y, changed_write=diff_w,
                           y_rate=round(diff_y/matched, 5) if matched else None,
                           write_rate=round(diff_w/matched, 5) if matched else None)
    return audit


def comparisons(rows, arms, summary):
    n = len(rows)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=5000) / n
    target = arms[-1]
    out = {}
    for a in arms[:-1]:
        win, tie, loss, *delta = summary["vs"][a]
        t = np.array([r["arms"][target]["s"] - r["arms"][a]["s"] for r in rows])
        dt = [round(float(x), 4) for x in (t.mean(), *np.quantile(weights @ t, [.025, .975]))]
        f = forks(rows, target, a)
        paired_write = sum(u["paired"] and u["changed_write"]
                           for u in (forks([r], target, a) for r in rows))
        out[a] = dict(wtl=[win, tie, loss], delta_pp=delta, dt_s=dt,
                      p=round(exact(win, loss), 8), paired_write=paired_write,
                      **{k: f[k] for k in ("identical", "fork", "paired", "matched_memory",
                                           "unmatched", "changed_write", "paired_gain")})
    return out


def mechanism(rows):
    """实际状态上重算决策。只有从同一前缀分出的执行才计后续影响。"""
    from .suffix_policy import Need, score
    decisions, users, fork = Counter(), Counter(), Counter()
    for r in rows:
        main = r["arms"]["v30"]
        flags = set()
        for ev in main.get("trace", []):
            if ev["kind"] == "suffix_conflict":
                decisions["conflict"] += 1
            if ev["kind"] != "suffix":
                continue
            plan = [Need(*x) for x in ev["needs"]]
            args = (ev["t"], ev["b"], ev["late"])
            full = score(plan, *args)
            local = score(plan[:1], *args)
            if full.review != ev["review"] or abs(full.gain-ev["gains"]["full"]) > 1e-10:
                raise ValueError("复核选择未复现")
            label = "now" if full.review else "defer" if full.index > 0 else "skip"
            tags = ["eligible", label]
            if len(plan) > 1:
                tags.append("tail")
            if ev["slack"] < 0 or ev["spare_steps"] < 0:
                tags.append("short")
            for name, other in (("local", local), ("noExit", score(plan, *args, exits=False)),
                                ("noClock", score(plan, *args, clock=False))):
                if other.review != full.review:
                    tags.append("flip_" + name)
            if len({score(plan, *args, survival=s, clarification=c).review
                    for s in (.35, .55, .75, .95) for c in (.7, .85, 1.)}) > 1:
                tags.append("sensitive")
            decisions.update(tags)
            flags.update(tags)
        users.update(flags)
        if "local30" not in r["arms"]:
            continue
        local = r["arms"]["local30"]
        same = forks([r], "v30", "local30")
        if not same["matched_memory"]:
            continue
        fork["matched"] += 1
        # Count already sent actions, not the number of model calls.
        j = next(i for i, (x, y) in enumerate(zip(main["nodes"], local["nodes"]))
                 if x[:3] != y[:3])
        before = sum(x[0] == "action" for x in main["nodes"][:j])
        replies = [[a for q, a in e["hist"] if q == "agent"] for e in (main, local)]
        if min(map(len, replies)) <= before:
            fork["one_missing"] += 1
        elif replies[0][before] == replies[1][before]:
            fork["same_next"] += 1
            fork["same_next_changed_write"] += int(writes(main) != writes(local))
            fork["same_next_changed_y"] += int(main["y"] != local["y"])
        else:
            fork["different_next"] += 1
    return dict(decisions=decisions, users=users, vs_local=fork)


def report(p, dev):
    if not __debug__:
        raise RuntimeError("复核需启用断言")
    m = json.loads((p/"manifest.json").read_text())
    if (m["phase"] != "dev" or m["panel_seed"] != PANEL_SEED or m["candidate_log"] != 1
            or m["cache"] != "None" or not 0 < m["total"] <= len(dev)
            or m["tasks"] != dev[:m["total"]]):
        raise ValueError("仅接收无缓存、带候选日志的预登记开发样本")
    rows, arms, info = replay(p, "dev", {"dev": dev})
    audit = verify(rows, arms)
    if arms[-1] == "v30":
        audit["mechanism"] = mechanism(rows)
    s = json.loads((p/"summary.json").read_text())
    metrics = {}
    for a in arms:
        z = s["arms"][a]
        metrics[a] = dict(extra=z["review"], **{k: z[k] for k in
            ("ok", "rescued", "harm", "avg", "p95", "timeout", "flagged", "writes", "errors")})
    return dict(n=info["n"], target=arms[-1], commit=info["sha"], sha256=info["sha256"],
                wall=round(m["wall"], 3), audit=audit, arms=metrics,
                vs=comparisons(rows, arms, s))


def main(names):
    if not names or len(set(names)) != len(names) or any(
            not re.fullmatch(r"sf30[a-z0-9]*", name) for name in names):
        raise ValueError("请指定开发批次，如 sf30 sf30b")
    dev = splits(Path("results/external_tau_59a200c"))["dev"]
    results = {}
    models = None
    for name in names:
        path = Path("results/dav_live_" + name)
        results[name] = report(path, dev)
        current = json.loads((path/"manifest.json").read_text())["models"]
        if models is not None and models != current:
            raise ValueError("不同开发批次的模型指纹不一致")
        models = current
    if len({x["n"] for x in results.values()}) != 1:
        raise ValueError("开发批次的用户面板不一致")
    print(json.dumps(results, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1:])
