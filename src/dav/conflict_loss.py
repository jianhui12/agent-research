"""按题只取一个最接近的缺口。仅在面板关闭后使用；禁止作为策略输入。"""
import json
import sys
from pathlib import Path
from collections import Counter
from .conflict_ceiling import visible
from .conflict_sample import study
from .intent_pairs import stage
from .intent_scope import ticket
from .live_env import load
from .op_policy import WRITES
from .suffix_audit import observations, require
from .tx_audit import replay
from .tx_policy import key


def delta(a,b):
    if a["name"] != b["name"]:
        return (100, "operation")
    x,y = a["kwargs"], b["kwargs"]
    if x.get("order_id") != y.get("order_id"):
        return (80, "order")
    wrong = {k for k in set(x)|set(y) if x.get(k)!=y.get(k)}
    if not wrong:
        return 0, "exact"
    if len(wrong)>1:
        return len(wrong), "several"
    f = wrong.pop()
    return 1, f if f in ("payment_method_id","item_ids","new_item_ids","reason") else "other"


def explain(e, a):
    h,cand,_,attempts = observations(e)
    token = key(a)
    code = stage(e,token)
    out = Counter({code:1})
    if code == "no_exact_candidate":
        read = visible(h,a)
        out["missing_"+read] += 1
        if read == "ready":
            proposals = [delta(b,a) for i,_,b in cand if ticket(h[:i],a)]
            d = min(proposals,default=(101,"none"))[1]
            out["nearest_"+d] += 1
            panels = [x for x in e["trace"] if x["kind"]=="panel"
                      and ticket(h[:x["index"]],a)]
            out["ready_panel"] += int(bool(panels))
            out["ready_second"] += int(any(x["second"] for x in panels))
    if code == "no_exact_disclosure":
        out["ever_eligible_exact"] += int(any(key(b)==token and ticket(h[:i],b) is not None
                                              for i,_,b in cand))
    for k in ("disclose","redisclose","conflict"):
        ids = {x["index"] for x in e["trace"] if x["kind"]==k}
        for i in ids:
            if i+1 < len(h) and h[i+1][0]=="customer":
                reply = h[i+1][1]
                out[k+"_yes_stop"] += int(reply.strip().lower().startswith("yes") and "###STOP###" in reply)
    out["unmatched_accepted"] += int(any(k!=token and z=="accepted" for i,k,z in attempts))
    return out


def main(name):
    root = Path("results/external_tau_59a200c")
    rows, arms, info = replay(Path("results/dav_live_"+name), "dev", study(root,name))
    cat = load(root)["retail/train"]
    out = {k:Counter() for k in arms if "_" not in k}
    for r in rows:
        ref, = [dict(name=a.name,kwargs=a.kwargs) for a in cat[r["index"]].actions if a.name in WRITES]
        for k in out:
            out[k].update(explain(r["arms"][k], ref))
    require(info["n"] == 12)
    print(json.dumps(dict(ledger=info,arms=out),sort_keys=True))


if __name__=="__main__":
    main(sys.argv[1])
