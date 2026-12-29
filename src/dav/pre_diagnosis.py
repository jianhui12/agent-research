"""只读独立试验。事后结构可行与当时实际方案分开计数。"""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .intent_chain import trajectory
from .link_audit import differences, reference
from .link_evidence import evidence
from .link_events import events, pair
from .link_location import locate
from .op_policy import lookup, records
from .pre_panel import tasks
from .pre_study import study, ARMS
from .suffix_audit import observations, require
from .tx_audit import replay
from .tx_policy import key, build
from .tx_sample import SEED


def catalog_status(h, ref):
    k = ref["kwargs"]
    if "new_item_ids" not in k:
        return Counter()
    order = lookup(h)[2].get(k["order_id"])
    if not order:
        return Counter(catalog_needed=1)
    ids = {x["product_id"] for x in order["items"] if x["item_id"] in k["item_ids"]}
    seen = {v["product_id"] for a,v in records(h) if a["name"]=="get_product_details"
            and isinstance(v,dict) and v.get("product_id")==a["kwargs"]["product_id"]}
    return Counter(catalog_needed=1, catalog_complete=int(bool(ids) and ids<=seen))


def set_key(a):
    """附加诊断。只放宽原商品与其替代品整体一起置换，不改变正式指标。"""
    k = a["kwargs"]
    if not k.get("item_ids"):
        return key(a)
    new = k.get("new_item_ids",[None]*len(k["item_ids"]))
    if len(new)!=len(k["item_ids"]):
        return key(a)
    joined = sorted(zip(k["item_ids"],new))
    kwargs = dict(k,item_ids=[pair[0] for pair in joined])
    if "new_item_ids" in k:
        kwargs["new_item_ids"] = [pair[1] for pair in joined]
    return key(dict(a,kwargs=kwargs))


def row_stats(e, ref):
    h,cand,_,attempts=observations(e)
    end=min([i for i,_,_ in attempts]+[len(h)])
    h=h[:end]
    c=catalog_status(h,ref)
    c.update(evidence(e,ref))
    z=events(e,ref)
    correct = any(key(a)==key(ref) for i,src,a in cand if src!="attempt")
    equivalent = any(set_key(a)==set_key(ref) for i,src,a in cand
                     if src!="attempt" and a.get("name")==ref["name"])
    c.update(draft=int(correct),reordered_only=int(equivalent and not correct),
             disclosed=int(bool(z["exact_disclosed"])),valid=int(bool(z["exact_valid"])),
             submitted=int(bool(z["exact_submitted"])),receipt=int(bool(z["exact_receipt"])),
             stopped=int(bool(z["exact_stop"])),renewed=int(bool(z["renewed_disclosed"])),
             off_plan=int(bool(z["off_disclosed"])),updated=int(any(
                 x["kind"]=="joint_update" for x in e["trace"])),
             strict=trajectory(e,[ref])["strict"])
    require(c["strict"]==c["success"] and c["receipt"]<=c["submitted"]<=c["valid"]<=c["disclosed"]<=c["draft"])
    return c


def same_inputs(e, ref):
    """锁定 v40 实际到达的全部决策前缀，两臂都不能继续询问或补读。"""
    h = [tuple(x) for x in e["hist"]]
    seen = Counter(n=1)
    for x in e["trace"]:
        if x["kind"]!="space":
            continue
        pre = h[:x["index"]]
        question, oid = locate(pre)
        require(oid and not question)
        seen["sites"]+=1
        for arm in ("v40","v41"):
            agent = build(arm,[],"",None)
            agent.oid = oid
            z = agent.plan(pre,x["prior"])
            if arm=="v40":
                require(z["choices"]==x["choices"] and z["missing"]==x["missing"])
            if ref in z["choices"]:
                seen[arm+"_covered"]=1
                if not z["missing"] and len(z["choices"])==1:
                    seen[arm+"_ready"]=1
            if z.get("read"):
                seen[arm+"_needs_read"]=1
            if z.get("prompt"):
                seen[arm+"_new_question"]=1
    for k in ("covered","ready"):
        diff=seen["v41_"+k]-seen["v40_"+k]
        seen[k+"_win"]=int(diff>0)
        seen[k+"_loss"]=int(diff<0)
    return seen


def analyze():
    root=Path("results/external_tau_59a200c")
    rows,arms,ledger=replay(Path("results/dav_live_pre41"),"dev",study(root,"pre41"))
    require(len(rows)==24 and arms==ARMS)
    cat={"retail/pre41":tasks(root)}
    stats=defaultdict(lambda:defaultdict(Counter))
    outcomes=defaultdict(list)
    shadow=Counter()
    contrasts=defaultdict(Counter)
    for r in rows:
        ref=reference(cat,r)
        shadow.update(same_inputs(r["arms"]["v40"],ref))
        op=ref["name"].split("_")[0]
        multi=len(ref["kwargs"].get("item_ids",[]))>1
        for a in ("v40","joint41","confirm41","freeze41","v41"):
            c=row_stats(r["arms"][a],ref)
            for label in ("all",op,"two" if multi else "other"):
                stats[label][a].update(c)
            outcomes[a].append(c["strict"])
        for left,right in (("v41","joint41"),("confirm41","v40")):
            contrasts[left+"_"+right].update(pair(r["arms"][left],r["arms"][right],ref))
    w=np.random.default_rng(SEED).multinomial(24,np.full(24,1/24),size=5000)/24
    ablation={a+"_"+b:differences(outcomes[a],outcomes[b],w)
              for a,b in (("v41","v40"),("v41","confirm41"),("joint41","v40"),
                          ("v41","joint41"),("confirm41","v40"),("v41","freeze41"))}
    return dict(ledger=ledger,funnel=stats,strict_pairs=ablation,confirmation=contrasts,
                v40_static_prefix=shadow)


if __name__=="__main__":
    print(json.dumps(analyze(),allow_nan=False,sort_keys=True))
