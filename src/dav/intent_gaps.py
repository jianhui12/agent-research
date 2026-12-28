"""只读归因。先按实际被阻的候选查准入原因，再与参考和实际效果关联。"""
from collections import Counter
import json
from pathlib import Path
import sys

from .intent_single import study
from .intent_scope import SCHEMA, ticket
from .op_policy import lookup, account, admissible, action, records, WRITES
from .live_env import load
from .tx_audit import replay
from .tx_policy import key
from .suffix_audit import require, observations


def reason(h, a):
    uid, _, orders = lookup(h)
    name, kw = a["name"], a["kwargs"]
    if not uid:
        return "no_identity"
    if set(kw) != SCHEMA.get(name, set()):
        return "schema"
    oid = kw.get("order_id")
    if oid and (not isinstance(oid, str) or oid not in orders):
        return "order"
    o = orders.get(oid, {})
    if not admissible(h, a):
        if name.endswith("_items"):
            if o.get("status") != ("pending" if "pending" in name else "delivered"):
                return "status"
            old = kw["item_ids"]
            if not isinstance(old, list) or not old or not all(isinstance(x, str) for x in old):
                return "old_item_format"
            if not Counter(old) <= Counter(x["item_id"] for x in o["items"]):
                return "old_item"
            return "refund_or_shape"
        return "reason_or_status"
    if ticket(h, a):
        return "other"
    pm = kw.get("payment_method_id")
    if pm is not None and (not isinstance(pm, str) or pm not in account(h).get("payment_methods", {})):
        return "method"
    if "new_item_ids" in kw:
        for old, new in zip(kw["item_ids"], kw["new_item_ids"]):
            pid = next(x for x in o["items"] if x["item_id"] == old)["product_id"]
            read = action("get_product_details", product_id=pid)
            cat = next((r for op, r in reversed(list(records(h))) if op == read), None)
            if not isinstance(cat, dict):
                return "missing_catalog"
            if (not isinstance(new, str) or new == old or
                    not cat.get("variants", {}).get(new, {}).get("available")):
                return "replacement"
    return "amount_status_or_other"


def audit(e, refs):
    h, _, _, attempts = observations(e)
    out = Counter()
    proposal = None
    for ev in e["trace"]:
        if ev["kind"] == "candidate" and ev["source"] == "plan":
            proposal = ev
        if ev["kind"] == "blocked":
            require(bool(proposal))
            a = proposal["action"]
            r = reason(h[:proposal["index"]], a)
            out["block_" + r] += 1
            out["blocked"] += 1
            out["blocked_exact"] += int(key(a) in refs)
            proposal = None
    if out["blocked"]:
        out["affected"] += 1
    out["ok_with_write" if attempts else "ok_without_write"] += e["y"]
    out["ok_all_exact"] += int(e["y"] and refs <= Counter(k for i,k,z in attempts if z == "accepted"))
    return out


def main(name):
    require(__debug__ and name in ("ic31","ic32","ic33"))
    root = Path("results/external_tau_59a200c")
    rows, arms, info = replay(Path("results/dav_live_"+name), "dev", study(root, name))
    cat = load(root)["retail/train"]
    out = {}
    for arm in ("plain","v30","direct31","v31","ask32","direct32","reset32","v32","long33","broad33","direct33","v33"):
        if arm not in arms:
            continue
        v = Counter()
        for row in rows:
            task = cat[row["index"]]
            refs = Counter(key(action(x.name, **x.kwargs)) for x in task.actions if x.name in WRITES)
            e = row["arms"][arm]
            if arm in ("plain","v30"):
                e = dict(e, trace=[])
            v.update(audit(e, refs))
        out[arm] = v
    print(json.dumps(dict(ledger=info, counts=out), sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
