"""旧目标、新目标与可兑换许可分开核验，不把直接完成归于重授权。"""
from collections import Counter, defaultdict
import json
from pathlib import Path

from .intent_chain import trajectory
from .link_events import _issued
from .pre_study import revision, REV_ARMS
from .suffix_audit import observations, require
from .tx_audit import replay
from .tx_policy import key


def audit(e, old, new, guarded=True):
    require(key(old)!=key(new))
    h,cand,_,attempts=observations(e)
    signed=_issued(e,h,cand)
    first=[i for i,x in signed.items() if x["token"]==key(old) and not x["renewed"]]
    target=[i for i,x in signed.items() if x["token"]==key(new)]
    invalid={x["index"] for x in e["trace"] if x["kind"]=="invalidated"}
    redeemed={x["index"] for x in e["trace"] if x["kind"]=="redeem"}
    accepted={(i,k) for i,k,state in attempts if state=="accepted"}
    strict=trajectory(e,[new])["strict"]
    c=Counter(n=1,strict=strict,old_write=int(any(k==key(old) for _,k in accepted)),
              final_write=int(any(k==key(new) for _,k in accepted)))
    if not guarded:
        return c
    expired=[i for i in first if i+2 in invalid and not signed[i]["approved"]]
    revised=[j for j in target if signed[j]["renewed"] and any(i<j for i in expired)
             and signed[j]["changed"]]
    valid=[j for j in revised if signed[j]["approved"]]
    paid=[j for j in valid if j+2 in redeemed and (j+2,key(new)) in accepted]
    c.update(initial=int(bool(first)),initial_stop=int(any(signed[i]["stop"] for i in first)),
             invalidated=int(bool(expired)),final_disclosed=int(bool(target)),
             final_stop=int(any(signed[i]["stop"] for i in target)),
             renewed=int(bool(revised)),reapproved=int(bool(valid)),
             complete_chain=int(bool(paid and strict)),strict_outside_chain=int(bool(strict and not paid)))
    require(c["complete_chain"]<=c["reapproved"]<=c["renewed"]<=c["invalidated"]<=c["initial"])
    for j,k,_ in attempts:
        require(j-2 in signed and signed[j-2]["approved"] and signed[j-2]["token"]==k and j in redeemed)
    return c


def check_metadata(actual, expected):
    # changed_fields uses integer bins before serialization. Compare both in JSON form.
    require(actual==json.loads(json.dumps(expected,allow_nan=False)))


def analyze():
    from .pre_revision import initial, tasks, summary
    root=Path("results/external_tau_59a200c")
    p=Path("results/dav_live_rev41")
    rows,arms,ledger=replay(p,"dev",revision(root,"rev41"))
    require(arms==REV_ARMS and len(rows)==12)
    check_metadata(json.loads((p/"manifest.json").read_text())["rev41"],summary(root))
    stats=defaultdict(lambda:defaultdict(Counter))
    for row,t,u in zip(rows,initial(root),tasks(root)):
        require(t.user_id==u.user_id and len(t.actions)==len(u.actions)==1)
        old,new=[dict(name=v.actions[0].name,kwargs=v.actions[0].kwargs) for v in (t,u)]
        require(old["name"]==new["name"] and old["kwargs"]["order_id"]==new["kwargs"]["order_id"])
        for arm in ("plain","v40","freeze41","v41"):
            c=audit(row["arms"][arm],old,new,arm!="plain")
            for label in ("all",new["name"].split("_")[0]):
                stats[label][arm].update(c)
    return dict(ledger=ledger,stats=stats)


if __name__=="__main__":
    print(json.dumps(analyze(),allow_nan=False,sort_keys=True))
