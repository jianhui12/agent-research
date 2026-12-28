"""只在两个已结束的开发批次计算公开证据覆盖。绝不续跑。"""
from collections import Counter
import json
from pathlib import Path

from .op_policy import account, action, admissible, lookup, records, WRITES
from .suffix_audit import observations, require
from .suffix_binding import propose
from .suffix_sample import splits, load
from .tx_audit import replay
from .tx_policy import key


def assess(prefix, ref):
    """参考操作在公开记录中的最远可核验层。不能推断客户会同意。"""
    uid, _, orders = lookup(prefix)
    name, kw = ref["name"], ref["kwargs"]
    number = kw.get("order_id")
    if not uid or not number or number not in orders:
        return 0
    if not admissible(prefix, ref):
        return 1
    o = orders[number]
    pm = kw.get("payment_method_id")
    if pm and pm not in account(prefix).get("payment_methods", {}) and not any(
            p.get("payment_method_id") == pm for p in o.get("payment_history", [])):
        return 2
    if name in ("modify_pending_order_items", "exchange_delivered_order_items"):
        for old, new in zip(kw["item_ids"], kw["new_item_ids"]):
            products = {it["product_id"] for it in o["items"] if it["item_id"] == old}
            if len(products) != 1:
                return 3
            pid = products.pop()
            cat = next((r for a, r in reversed(list(records(prefix)))
                        if a == action("get_product_details", product_id=pid)
                        and isinstance(r, dict) and r.get("product_id") == pid), {})
            if cat.get("variants", {}).get(new, {}).get("available") is not True:
                return 3
    return 4


LEVELS = ("order_unseen", "gate_block", "payment_unseen", "variant_unseen", "fields_visible")


def frontier(e, refs):
    """主分类只看从未观测到精确候选的参考项，按用户/效果分别汇总。"""
    h, candidates, _, _ = observations(e)
    target = Counter(map(key, refs))
    logged = Counter(k for i, k in {(i, key(a)) for i, _, a in candidates})
    omitted = target - logged
    levels = {k: 0 for k in omitted}
    proposed = set()
    plausible = set()
    nodes = [z for z in e["nodes"] if z[0] == "action"]
    for j, (_, _, _, state) in enumerate(nodes):
        i = 1 + 2*j
        if not state or state[2] <= 0 or state[3] <= 0 or i > len(h):
            continue
        prefix = h[:i]
        require(all("###STOP###" not in s for r, s in prefix if r == "customer"))
        require(state[3] == 18 - j)
        shadow = propose(prefix)
        if shadow:
            proposed.add(key(shadow))
        for k in omitted:
            ref = json.loads(k)
            oid = ref["kwargs"].get("order_id")
            # lookup 读取的是原始查单。首次触及该单后不再沿用旧快照。
            if any(a["name"] in WRITES and a["kwargs"].get("order_id") == oid
                   for a, _ in records(prefix)):
                continue
            level = assess(prefix, ref)
            levels[k] = max(levels[k], level)
            if level == 4 and state[2] >= 2.8 and state[3] >= 3:
                plausible.add(k)
    out = Counter(tasks=1, missing=sum(omitted.values()), with_missing=int(bool(omitted)))
    for k, n in omitted.items():
        out[LEVELS[levels[k]]] += n
        if k in plausible:
            out["with_template_time"] += n
    out["shadow_distinct"] = len(proposed)
    out["shadow_exact"] = len(proposed & target.keys())
    out["shadow_other"] = len(proposed - target.keys())
    out["shadow_new_exact"] = len(proposed & omitted.keys())
    out["users_new_exact"] = int(bool(proposed & omitted.keys()))
    out["users_new_full"] = int(bool(omitted) and target <= logged + Counter(proposed))
    require(sum(out[k] for k in LEVELS) == out["missing"])
    return out


def main():
    root = Path("results/external_tau_59a200c")
    dev, cat = splits(root)["dev"], load(root)["retail/train"]
    result = {}
    for run, arm in [("sf30", "v29"), ("sf30b", "v29"), ("sf30b", "v30")]:
        p = Path("results/dav_live_"+run)
        rows, _, info = replay(p, "dev", {"dev": dev})
        require(len(rows) == len(dev) and json.loads((p/"manifest.json").read_text())["candidate_log"] == 1)
        out = {"single": Counter(), "multi": Counter()}
        for row in rows:
            refs = [action(a.name, **a.kwargs) for a in cat[row["index"]].actions if a.name in WRITES]
            out["single" if len(refs) == 1 else "multi"].update(frontier(row["arms"][arm], refs))
        result[run+"_"+arm] = dict(sha256=info["sha256"], **out)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
