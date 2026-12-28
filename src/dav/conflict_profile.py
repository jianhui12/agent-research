"""v35 仅修复候选入口的账户关联。既有交易门、原始历史和签发协议不变。"""
from collections import Counter
from pathlib import Path
import json

from .conflict_policy import ARMS, Conflict, request
from .conflict_sample import study
from .op_policy import account, action, identity, lookup, records, WRITES
from .tx_audit import replay


def matched(h):
    """Associate a profile with a unique earlier authentication and the exact observed read."""
    uid, _, orders = lookup(h)
    blocked = (uid, {}, orders)
    if not uid or not orders:
        return blocked
    expected = action("get_user_details",user_id=uid)
    profile = None
    for i,(r,a) in enumerate(h[:-1]):
        if r!="agent" or a["name"]!="get_user_details" or h[i+1][0]!="tool":
            continue
        if a != expected or identity(h[:i]) != uid:
            return blocked
        _, row = next(records(h[i:i+2]))
        if not isinstance(row,dict) or row.get("user_id",uid)!=uid:
            return blocked
        profile = row
    if not profile or profile != account(h):
        return blocked
    ids = profile.get("orders")
    if not isinstance(ids,list) or not all(isinstance(v,str) for v in ids) or not set(orders)<=set(ids):
        return blocked
    if not all(o.get("user_id")==uid and o.get("order_id")==k for k,o in orders.items()):
        return blocked
    # Local view only. Do not append a simulated reply or rewrite the raw evidence.
    return uid, dict(profile,user_id=uid), orders


class Linked(Conflict):
    read = staticmethod(matched)
    choice_read = staticmethod(matched)


def make(arm,*args):
    old = arm[:-2]+"34"
    if not arm.endswith("35") or old not in ARMS:
        raise ValueError(arm)
    return Linked(old,*args)


def main():
    root = Path("results/external_tau_59a200c")
    rows, _, info = replay(Path("results/dav_live_mc34"),"dev",study(root,"mc34"))
    report = Counter()
    for r in rows:
        h = r["arms"]["v34"]["hist"]
        ready = old = prompt = False
        for j,(role,a) in enumerate(h):
            if role != "agent":
                continue
            prefix = h[:j]
            if any(b["name"] in WRITES for b,_ in records(prefix)):
                break
            if not matched(prefix)[1]:
                continue
            old |= bool(lookup(prefix)[1])
            ready = True
            prompt |= bool(request(prefix,"",matched))
        report.update(previous=old, linked=ready, prompt=prompt)
    print(json.dumps(dict(ledger=info,users=report)))


if __name__ == "__main__":
    main()
