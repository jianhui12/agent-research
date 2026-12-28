"""只在 ic33 结束后离线检查参考操作的前置证据。永不返回控制器。"""
from collections import Counter
from pathlib import Path
import json
from .intent_single import study
from .intent_scope import ticket
from .intent_pairs import stage
from .op_policy import lookup, WRITES, product_gap
from .live_env import load
from .suffix_audit import require
from .tx_audit import replay
from .tx_policy import key


def visible(h, a):
    oid = a["kwargs"].get("order_id")
    evidence = "not_identified"
    rank = ["not_identified","target_not_read","catalog_not_read","still_blocked","ready"]
    for j, (r, _) in enumerate(h):
        if r != "agent":
            continue
        prefix = h[:j]
        u, _, orders = lookup(prefix)
        if ticket(prefix,a):
            return "ready"
        if not u:
            continue
        s = ("target_not_read" if oid and oid not in orders else
             "catalog_not_read" if product_gap(prefix,a) else "still_blocked")
        if rank.index(s) > rank.index(evidence):
            evidence = s
    return evidence


def main():
    root = Path("results/external_tau_59a200c")
    rows, _, info = replay(Path("results/dav_live_ic33"), "dev", study(root,"ic33"))
    cat = load(root)["retail/train"]
    out = {k:Counter() for k in ("v33","v33_missing","plain_only_on_v33","plain_only_on_plain")}
    for r in rows:
        ref, = [dict(name=a.name,kwargs=a.kwargs) for a in cat[r["index"]].actions if a.name in WRITES]
        e, b = r["arms"]["v33"], r["arms"]["plain"]
        v = visible(e["hist"],ref)
        out["v33"][v] += 1
        if stage(e,key(ref))=="no_exact_candidate":
            out["v33_missing"][v] += 1
        if b["y"] and not e["y"]:
            out["plain_only_on_v33"][v] += 1
            out["plain_only_on_plain"][visible(b["hist"],ref)] += 1
    require(sum(out["v33_missing"].values()) == 7)
    print(json.dumps(dict(ledger=info, evidence=out)))


if __name__ == "__main__":
    main()
