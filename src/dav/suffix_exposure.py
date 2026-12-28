"""开发集诊断。参考只用来分层并对齐线索，绝不修改在线计划。"""
from collections import Counter
from pathlib import Path
import json
import re

from .op_policy import account, lookup, words, WRITES
from .suffix_audit import observations, require
from .suffix_sample import load, splits
from .tx_audit import replay
from .tx_policy import key


def cues(prefix, ref):
    """只认显式订单编号或能区分操作的词。两种线索均不能建立授权。"""
    text = words(prefix)
    oid = ref["kwargs"].get("order_id")
    exact = bool(oid and oid in {"#" + x.upper() for x in re.findall(r"\b(w\d+)\b", text)})
    pattern = {
        "cancel_pending_order": r"cancel\w*",
        "return_delivered_order_items": r"return\w*|refund\w*",
        "exchange_delivered_order_items": r"exchange\w*|swap\w*|replace\w*",
        "modify_pending_order_payment": r"pay\w*|card|paypal",
        "modify_pending_order_address": r"address|shipping",
        "modify_pending_order_items": r"item\w*|size|color|colour|model|replace\w*",
    }.get(ref["name"])
    hint = bool(pattern and re.search(r"\b(?:"+pattern+r")\b", text))
    if ref["name"] == "modify_pending_order_items":
        item_ids = ref["kwargs"].get("item_ids", [])
        hint |= any(it["item_id"] in item_ids and it["name"].lower() in text
                    for it in lookup(prefix)[2].get(oid, {}).get("items", []))
    return exact, hint


def exposure(e, refs):
    h, cand, _, attempts = observations(e)
    gates = [z for z in e["trace"] if z["kind"] == "suffix"]
    out = Counter(tasks=1, gates=len(gates))
    out["multi_slot_gates"] = sum(len(z["needs"]) > 1 for z in gates)
    out["writes"] = len(attempts)
    if not gates:
        out["no_gate"] = 1
        out["no_gate_with_attempt"] = int(bool(attempts))
        out["no_gate_with_candidate"] = int(bool(cand))
        return out
    out["with_gate"] = 1
    # 一题多门只看首次，避免用执行较长的题加权。
    i = gates[0]["index"]
    prefix = h[:i]
    drafts = [a for j, s, a in cand if j == i and s == "draft"]
    require(bool(drafts))
    draft = drafts[0]
    pending = list(refs)
    for j, k, status in attempts:
        if j < i and status == "accepted":
            idx = next((a for a, x in enumerate(pending) if key(x) == k), None)
            if idx is not None:
                pending.pop(idx)
    out["two_or_more_refs_at_gate"] = int(len(pending) >= 2)
    out["draft_exact"] = int(draft in pending)
    if draft in pending:
        pending.remove(draft)
    else:
        idx = next((j for j, a in enumerate(pending) if a["name"] == draft["name"]
                    and a["kwargs"].get("order_id") == draft["kwargs"].get("order_id")), None)
        if idx is None:
            out["unaligned"] = 1
            return out
        pending.pop(idx)
    if not pending:
        out["no_other_reference"] = 1
        return out
    out["aligned_with_remaining"] = 1

    def observed(p):
        for ref in pending:
            exact, hint = cues(p, ref)
            if (exact and ref["kwargs"].get("order_id") != draft["kwargs"].get("order_id")
                    or hint and ref["name"] != draft["name"]):
                return True
        return False

    at_gate = observed(prefix)
    later = any(observed(h[:j]) for j in range(i + 2, len(h), 2))
    out["cue_at_gate" if at_gate else "cue_later" if later else "cue_unseen"] = 1
    ids = {"#" + x.upper() for x in re.findall(r"\b(w\d+)\b", words(prefix))}
    allowed = set(account(prefix).get("orders", [])) | set(lookup(prefix)[2])
    out["multiple_explicit_known"] = int(len(ids) > 1 and ids <= allowed)
    out["negative_or_change_word"] = int(bool(re.search(
        r"\b(?:except|instead|unless|don't|never|ignore|wait|without|but|not)\b",
        words(prefix).replace("’", "'"))))
    return out


def main():
    root = Path("results/external_tau_59a200c")
    p = Path("results/dav_live_sf30b")
    rows, _, info = replay(p, "dev", {"dev": splits(root)["dev"]})
    cat = load(root)["retail/train"]
    result = dict(multi=Counter(), single=Counter())
    for row in rows:
        refs = [dict(name=a.name, kwargs=a.kwargs) for a in cat[row["index"]].actions if a.name in WRITES]
        result["multi" if len(refs) > 1 else "single"].update(exposure(row["arms"]["v30"], refs))
    print(json.dumps(dict(sha256=info["sha256"], counts=result), sort_keys=True))


if __name__ == "__main__":
    main()
