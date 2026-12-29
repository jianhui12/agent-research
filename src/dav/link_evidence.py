"""失败分层和旧前缀交叉复算，不续写对话。仅在调用完求解器后使用参考动作评分。"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import re

from .intent_scope import ticket
from .intent_chain import trajectory
from .link_audit import reference
from .link_follow import study as follow, make as make40
from .link_location import locate
from .link_policy import make as make39
from .link_sample import study
from .open_joint import make as make38
from .open_sample import study as earlier
from .live_env import load
from .op_policy import lookup,records
from .suffix_audit import observations, require
from .tx_audit import replay
from .tx_policy import key


def evidence(e, ref):
    h,cand,_,attempts = observations(e)
    end=min([i for i,_,_ in attempts]+[len(h)])
    prefixes=[h[:i] for i in range(1,end+1,2) if not any(
        role=="customer" and "###STOP###" in x for role,x in h[:i])]
    prefix=prefixes[-1] if prefixes else []
    oid=ref["kwargs"].get("order_id")
    order=lookup(prefix)[2].get(oid)
    required=set()
    if order and ref["kwargs"].get("new_item_ids"):
        required={x["product_id"] for x in order["items"] if x["item_id"] in ref["kwargs"]["item_ids"]}
    seen={r["product_id"] for a,r in records(prefix) if a["name"]=="get_product_details"
          and isinstance(r,dict) and r.get("product_id")==a["kwargs"].get("product_id")}
    possible=any(ticket(z,ref) for z in prefixes)
    exact=any(x["kind"] in ("disclose","redisclose") and x["index"]<len(h) and
              any(i==x["index"] and source=="plan" and key(a)==key(ref) for i,source,a in cand)
              for x in e["trace"])
    accepted=any(k==key(ref) and s=="accepted" for _,k,s in attempts)
    strict=trajectory(e,[ref])["strict"]
    stage=("success" if strict else "post_write" if accepted else "after_disclosure" if exact else
           "not_read" if not order else "catalog_missing" if required-seen else
           "structural" if not possible else "possible_no_disclosure")
    asks=Counter(x["kwargs"]["content"] for role,x in prefix if role=="agent" and x["name"]=="respond"
                 and re.search(r"\border (?:id|number)\b",x["kwargs"]["content"],re.I))
    return Counter(n=1,possible=int(possible),correct_order=int(bool(order)),
                   repeated_number=int(any(v>1 for v in asks.values())),
                   repeated_number_turns=sum(n-1 for n in asks.values()),**{stage:1})


def crossed(e,ref):
    h,_,_,_=observations(e)
    agents=[make38("v38",[],"",None),make39("v39",[],"",None),make40("v40",[],"",None)]
    hits=set()
    n=0
    need=set()
    for x in e["trace"]:
        if x["kind"]!="space":
            continue
        n+=1
        pre=h[:x["index"]]
        q,agents[2].oid=locate(pre)
        for j,a in enumerate(agents):
            k="v"+str(j+38)
            if j==2 and q:
                need.add(k)
                continue
            z=a.plan(pre,x["prior"])
            if j==0:
                require(set(map(key,z["choices"]))==set(map(key,x["choices"])))
            if z["read"]:
                need.add(k)
            if key(ref) in set(map(key,z["choices"])):
                hits.add(k)
    return Counter(n=1,spaces=n,**{k:1 for k in hits},**{k+"_needs_more":1 for k in need})


def main():
    root=Path("results/external_tau_59a200c")
    cat=load(root)
    out={}
    for name,panel in [("oi38",earlier),("lk39",study),("lk39r2",study),("lk40",follow)]:
        rows,arms,ledger=replay(Path("results/dav_live_"+name),"dev",panel(root,name))
        total=defaultdict(Counter)
        for r in rows:
            ref=reference(cat,r)
            multi=len(ref["kwargs"].get("item_ids",[]))>1
            for a in ("v38","v39","v40"):
                if a in arms:
                    z=evidence(r["arms"][a],ref)
                    total[a].update(z)
                    if multi:
                        total[a+"_multi"].update(z)
            if name=="oi38" and ref["name"]=="exchange_delivered_order_items":
                result=crossed(r["arms"]["v38"],ref)
                total["same_exchange"].update(result)
                if multi:
                    total["same_multi"].update(result)
        out[name]=dict(ledger=ledger,counts=total)
    print(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    main()
