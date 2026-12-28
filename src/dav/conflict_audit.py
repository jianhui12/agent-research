"""只读复核多候选开发面板。参考操作限评分端使用，输出仅含分组汇总。"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from .conflict_sample import study
from .intent_audit import counts
from .intent_chain import empty_reward, trajectory
from .intent_pairs import stage
from .intent_replay import score_replay
from .intent_scope import ticket
from .live_env import load
from .op_policy import WRITES
from .suffix_audit import observations, require
from .suffix_report import report
from .tx_audit import replay
from .tx_policy import key


FIELDS = {"order_id", "item_ids", "new_item_ids", "payment_method_id", "reason",
          "name", "operation", "order", "items", "payment", "variant", "variants",
          "address", "refund", "replacement", "action", "method", "product", "sku"}


def coverage(h, event, ref):
    """各返回值是该决策点的二元指标，允许同一参考操作被多个来源提出。"""
    i = event["index"]
    require(0 < i <= len(h))
    pool = event["pool"]
    codes = set(map(key, pool))
    require(len(codes) == len(pool) and all(ticket(h[:i], b) for b in pool))
    p, s = event["primary"], event["second"]
    primary, second = key(p) == ref, key(s) == ref
    ground = any(key(b) == ref for b in event["ground"])
    feasible = ref in codes
    added = feasible and not primary
    return Counter(points=1, primary=int(primary), second=int(second), ground=int(ground),
                   feasible_panel=int(bool(pool)),
                   primary_valid=int(primary and bool(ticket(h[:i], p))),
                   extra_raw=int(not primary and (second or ground)), pool=int(feasible),
                   multiple=int(len(pool) >= 2), added=int(added),
                   added_second=int(added and second), added_ground=int(added and ground),
                   added_both=int(added and second and ground),
                   chosen=int(key(event["chosen"]) == ref))


def panel_stats(e, ref):
    h, cand, _, attempts = observations(e)
    events = e["trace"]
    panels = {x["index"]: x for x in events if x["kind"] == "panel"}
    require(len(panels) == sum(x["kind"] == "panel" for x in events))
    disclosed = {x["index"] for x in events if x["kind"] in ("disclose", "redisclose")
                 and x["index"] < len(h)}
    plans = {i:key(a) for i,source,a in cand if source == "plan" and i in disclosed}
    first, ever, c = Counter(), Counter(), Counter()
    for i, p in sorted(panels.items()):
        z = coverage(h, p, ref)
        if z["added"] and plans.get(i) == ref:
            z["added_disclosed_now"] = 1
            z["added_accepted_now"] = int((i+2, ref, "accepted") in attempts)
        if not first:
            first.update(z)
        for label, value in z.items():
            ever[label] = max(ever[label], value)
    if panels:
        ever["new_to_task"] = int(ever["pool"] and not ever["primary"])
        ever["added_and_ok"] = ever["added"] * e["y"]
    asks = [x for x in events if x["kind"] == "conflict"]
    replies = [x for x in events if x["kind"] in ("resolved", "unresolved")]
    require(len(replies) <= len(asks) <= 1)
    if not asks:
        return first, ever, c
    i, field = asks[0]["index"], asks[0]["field"]
    require(i in panels and len(panels[i]["pool"]) >= 2 and i not in disclosed)
    c["decided"] = 1
    if i == len(h):
        require(e["reason"] == "timeout" and not replies)
        return first, ever, c
    require(h[i][0] == "agent" and h[i][1]["name"] == "respond")
    c["sent"] = 1
    c["field_" + (field if field in FIELDS else "other")] = 1
    codes = set(map(key, panels[i]["pool"]))
    c["contains_exact"] = int(ref in codes)
    c["added_exact"] = int(ref in codes and key(panels[i]["primary"]) != ref)
    reply = h[i+1][1] if i+1 < len(h) and h[i+1][0] == "customer" else ""
    c["answered"] = int(bool(reply))
    c["stop"] = int("###STOP###" in reply)
    c["ok"] = e["y"]
    c["later_exact_disclosure"] = int(any(j>i and k == ref for j,k in plans.items()))
    c["later_exact_accept"] = int(any(j>i and k == ref and z == "accepted" for j,k,z in attempts))
    # 客户回答一个字段不构成授权，下一动作绝不能是写入。
    c["immediate_write"] = int(any(j == i+2 for j,_,_ in attempts))
    if replies:
        x = replies[0]
        require(x["index"] == i+2 and reply and not c["stop"])
        c[x["kind"]] = 1
        if x["kind"] == "resolved":
            token = key(x["action"])
            require(token in codes)
            c["selected_exact"] = int(token == ref)
            c["disclosed_selected"] = int(plans.get(i+2) == token)
            c["accepted_selected"] = int(c["disclosed_selected"] and (i+4,token,"accepted") in attempts)
            c["exact_chain"] = c["selected_exact"] * c["accepted_selected"]
            c["exact_chain_ok"] = c["exact_chain"] * e["y"]
    return first, ever, c


def compare(e, other, a, b):
    """逐题配对。把所有分歧与相同前缀、相同可选集的首次澄清另列。"""
    c = Counter(strict_win=int(a["chain"]["strict"] > b["chain"]["strict"]),
                strict_loss=int(a["chain"]["strict"] < b["chain"]["strict"]),
                cover_win=int(a["all"]["covered"] > b["all"]["covered"]),
                cover_loss=int(a["all"]["covered"] < b["all"]["covered"]))
    if not a["conflict"]["sent"]:
        return c
    i = next(x["index"] for x in e["trace"] if x["kind"] == "conflict")
    hist, d = e["hist"], other["hist"]
    if len(d) <= i or hist[:i] != d[:i] or hist[i] == d[i]:
        return c
    c["same_history"] = 1
    def pool(ep):
        return next((set(map(key,x["pool"])) for x in ep["trace"]
                     if x["kind"] == "panel" and x["index"] == i), None)
    if pool(e) == pool(other):
        c.update(same_pool=1, ask_win=int(e["y"] > other["y"]), ask_loss=int(e["y"] < other["y"]),
                 ask_strict_win=c["strict_win"], ask_strict_loss=c["strict_loss"])
    return c


def detail(e, refs, guarded):
    ref = key(refs[0])
    first, ever, conflict = panel_stats(e, ref)
    extra = [x for x in e["calls"] if x["role"] in ("propose","judge")]
    require(len(extra) == e["review"] <= 2)
    cost = Counter(calls=len(e["calls"]), extra=len(extra), extra_s=sum(x["seconds"] for x in extra),
                   panels=sum(x["kind"] == "panel" for x in e["trace"]))
    return dict(all=counts(e, refs, guarded), chain=trajectory(e, refs),
                loss=Counter([stage(e, ref)]), first=first, any=ever, conflict=conflict, cost=cost)


def collect(name, rescore=False):
    root = Path("results/external_tau_59a200c")
    path = Path("results/dav_live_"+name)
    panels = study(root, name)
    s = report(path, panels["dev"])
    rows, arms, ledger = replay(path, "dev", panels)
    main = [a for a in arms if not a.startswith(("clone_", "fresh_"))]
    require(len(rows) == s["n"] == len(panels["dev"]) == 12 and
            arms[-1] == s["target"] and ledger["sha256"] == s["sha256"])
    cat = load(root)["retail/train"]
    if rescore:
        scores = score_replay(rows, cat, main)
        empty = Counter()
        for r in rows:
            neutral, unchanged = empty_reward(r)
            empty.update(n=1, reward=neutral, unchanged=unchanged)
            for k in main:
                empty[k+"_ok_empty"] += neutral * r["arms"][k]["y"]
        require(all(scores[k]["score"] == s["arms"][k]["ok"] for k in main))
        return dict(ledger=ledger, scores=scores, empty=empty)
    manifest = json.loads((path/"manifest.json").read_text())
    closed = json.loads(path.with_name(path.name+"_pool").joinpath("closed.json").read_text())
    require(manifest["commit"] == s["commit"] and manifest["pid"] == ledger["pid"])
    s.update(pid=manifest["pid"], study=manifest["study"], models=manifest["models"],
             gpu_seconds=closed["gpu_seconds"])
    by = {k:defaultdict(Counter) for k in main}
    strata, pairs, repeat = defaultdict(Counter), defaultdict(Counter), Counter()
    for r in rows:
        refs = [dict(name=x.name, kwargs=x.kwargs) for x in cat[r["index"]].actions if x.name in WRITES]
        require(len(refs) == 1)
        row = r["arms"]
        kind = refs[0]["name"].split("_")[0]
        strata[kind]["n"] += 1
        d = {}
        for arm, e in row.items():
            if arm not in by:
                a = counts(e,refs,True)
                repeat.update({k:a[k] for k in ("ticket_fail","ticket_ok","writes")})
                continue
            d[arm] = detail(e, refs, arm != "plain")
            for label, v in d[arm].items():
                by[arm][label].update(v)
            strata[kind][arm] += e["y"]
        t = arms[-1]
        for arm in main:
            if arm != t:
                pairs[arm].update(compare(row[t], row[arm], d[t], d[arm]))
    for arm, data in by.items():
        require(sum(data["loss"].values()) == s["n"] and data["cost"]["extra"] == s["arms"][arm]["extra"])
        require(all(data["all"][f] == s["arms"][arm][f] for f in ("ok","writes")))
    s["audit"]["repeated"] = repeat
    s.update(details=by, strata=strata, paired=pairs)
    return s


def main():
    parser = ArgumentParser()
    parser.add_argument("name", choices=("mc34","mc35","mc36"))
    parser.add_argument("--replay", action="store_true")
    opt = parser.parse_args()
    require(__debug__)
    print(json.dumps(collect(opt.name, opt.replay), allow_nan=False))


if __name__ == "__main__":
    main()
