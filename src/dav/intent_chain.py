"""已关闭面板的只读诊断。目标只用于评分，不回传策略。"""
from collections import Counter
import json
from pathlib import Path
import sys

from .intent_single import study
from .live_env import environment, load
from .op_policy import WRITES, lookup
from .suffix_audit import observations, require
from .suffix_binding import mentions
from .tx_audit import replay
from .tx_policy import key


def vocabulary(h, refs):
    terms = set()
    orders = lookup(h)[2]
    for a in refs:
        k = a["kwargs"]
        oid = k.get("order_id", "")
        if oid:
            terms.add(("order", oid.lower().lstrip("#")))
        if k.get("payment_method_id"):
            terms.add(("payment", k["payment_method_id"].lower()))
        if k.get("reason"):
            terms.add(("reason", k["reason"].lower()))
        for sku in k.get("item_ids", []):
            terms.add(("item", sku.lower()))
            for x in orders.get(oid, {}).get("items", []):
                if x["item_id"] == sku:
                    terms.add(("name", x["name"].lower()))
        for sku in k.get("new_item_ids", []):
            terms.add(("variant", sku.lower()))
    return terms


def novel(h, reply, terms):
    def extract(text):
        text = text.lower()
        return {(k, v) for k, v in terms if mentions(text, v)}
    known = set()
    for who, s in h:
        if who == "customer":
            known.update(extract(s))
    return extract(reply) - known


def first(h, i):
    return next((s for who, s in h[i:] if who == "customer"), "")


def cues(e, other, refs):
    c = Counter()
    h = [tuple(z) for z in e["hist"]]
    d = [tuple(z) for z in other["hist"]]
    for x in e["trace"]:
        if x["kind"] != "scope_ask" or x["index"] >= len(h):
            continue
        i = x["index"]
        c["sent"] += 1
        terms = vocabulary(h[:i], refs)
        reply = first(h, i)
        new = novel(h[:i], reply, terms)
        c["reply"] += int(bool(reply))
        c["new"] += int(bool(new))
        c["new_success"] += int(bool(new) and e["y"])
        c["new_stop"] += int(bool(new) and "###STOP###" in reply)
        c["new_write"] += int(bool(new) and any(
            r == "agent" and b["name"] in WRITES for r, b in h[i:]))
        for field in {k for k, v in new}:
            c["first_" + field] += 1
        if d[:i] == h[:i] and len(d) > i and h[i] != d[i]:
            c["same_prefix"] += 1
            alt = novel(d[:i], first(d, i), terms)
            c["direct_new"] += int(bool(alt))
            c["ask_new"] += int(bool(new))
            c["only_ask"] += int(bool(new) and not alt)
            c["only_direct"] += int(bool(alt) and not new)
            c["only_ask_net"] += int(bool(new) and not alt) * (e["y"] - other["y"])
    return c


def trajectory(e, refs):
    h, cand, _, attempts = observations(e)
    target = Counter(map(key, refs))
    accepted = Counter(k for i,k,s in attempts if s == "accepted")
    c = Counter(ok=e["y"], accepted_any=int(bool(accepted)),
                complete=int(target == accepted), strict=int(bool(e["y"]) and target == accepted))
    fresh = set()
    for x in e.get("trace", []):
        if x["kind"] == "target_ask":
            c["target_" + x["field"]] += 1
        if x["kind"] == "redisclose":
            sent = next((k for j,k,z in attempts if j == x["index"]+2 and z == "accepted"), None)
            if sent:
                c["renewed_accepted"] += 1
                c["renewed_exact"] += int(sent in target)
                c["renewed_win"] += e["y"]
                c["renewed_changed_goods"] += int(bool(set(x["changed"]) & {
                    "item_ids", "new_item_ids", "items", "variants"}))
        if x["kind"] != "repaired":
            continue
        i = x["index"]
        plan, = [key(a) for j,src,a in cand if i == j and src == "plan"]
        c["repair"] += 1
        c["repair_correct"] += int(plan in target)
        disclosed = any(t["kind"] in ("disclose","redisclose") and t["index"] == i
                        for t in e["trace"]) and i < len(h)
        c["repair_disclosed"] += int(disclosed)
        if disclosed and (i+2, plan, "accepted") in attempts:
            c["repair_accepted"] += 1
            c["repair_accepted_correct"] += int(plan in target)
            fresh.add(i)
    c["ok_repaired_directly"] += int(bool(fresh) and e["y"])
    return c


def empty_reward(r):
    def unavailable(*args):
        raise AssertionError("offline")
    env = environment(r, unavailable)
    require(not env.actions)
    before = env.get_data_hash()
    result = env.calculate_reward()
    return int(result.reward == 1.), int(env.get_data_hash() == before)


def main(name):
    require(__debug__ and name in ("ic31","ic32","ic33"))
    root = Path("results/external_tau_59a200c")
    rows, arms, info = replay(Path("results/dav_live_"+name), "dev", study(root, name))
    cat = load(root)["retail/train"]
    target = arms[-1]
    direct = "direct"+target[1:]
    out = {k: Counter() for k in arms if "_" not in k}
    signals = Counter()
    for r in rows:
        refs = [dict(name=a.name, kwargs=a.kwargs) for a in cat[r["index"]].actions if a.name in WRITES]
        require(refs)
        neutral, unchanged = empty_reward(r)
        signals["empty_reward"] += neutral
        signals["unchanged_reference_db"] += unchanged
        signals.update(cues(r["arms"][target], r["arms"][direct], refs))
        for k in out:
            e = r["arms"][k]
            out[k].update(trajectory(e, refs))
            out[k]["ok_empty_target"] += neutral * e["y"]
            out[k]["ok_nonempty_target"] += (1-neutral)*e["y"]
            out[k]["nonempty_target"] += 1-neutral
    print(json.dumps(dict(ledger=info, signals=signals, arms=out), sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
