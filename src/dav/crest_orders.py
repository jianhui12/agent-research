"""在固定的外部零售库上生成互斥的双件改款会话。仅在内存副本执行。"""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
from .tau_tasks import Sandbox, PIN

ROOT = Path("results/external_tau_59a200c")
TOOL = "modify_pending_order_items"


def read():
    box = Sandbox(ROOT)
    return box, {k:json.loads(v) for k,v in box.tables["retail"].items()}


def build(db):
    choices = {}
    for key, order in sorted(db["orders"].items()):
        if order["status"] != "pending":
            continue
        uid = order["user_id"]
        cards = [k for k,m in db["users"][uid]["payment_methods"].items()
                 if m["source"] != "gift_card"]
        if not cards:
            continue
        r = Random("crest110/catalog/"+key)
        ids = [v["item_id"] for v in order["items"]]
        good = []
        for item in order["items"]:
            old, pid = item["item_id"], item["product_id"]
            if ids.count(old) != 1:
                continue
            prod = db["products"][pid]
            avail = [(vid,d["options"]) for vid,d in sorted(prod["variants"].items())
                     if d["available"] and vid not in ids]
            pairs = []
            for (a,x),(b,y) in combinations(avail,2):
                fields = sorted(f for f in x.keys() & y.keys() if x[f]!=y[f])
                if fields:
                    pairs.append((a,b,r.choice(fields)))
            if not pairs:
                continue
            a,b,f = r.choice(pairs)
            vec = [a,b]
            r.shuffle(vec)
            vals = [str(prod["variants"][j]["options"][f]) for j in vec]
            if vals[0] != vals[1]:
                good.append((old,pid,prod["name"],f,vec,vals))
        pairs = [(x,y) for x,y in combinations(good,2) if x[1]!=y[1]]
        if pairs:
            choices.setdefault(uid,[]).append((key,sorted(cards)[0],r.choice(pairs)))
    users = sorted(choices)
    Random(811009).shuffle(users)
    return [choices[u] for u in users]


def action(task,code):
    if type(code)!=int or not 0 <= code < 4:
        raise ValueError("variant pair")
    key,card,pair = task
    return TOOL, dict(order_id=key, item_ids=[x[0] for x in pair],
                      new_item_ids=[x[4][(code>>j)&1] for j,x in enumerate(pair)],
                      payment_method_id=card)


def apply(box,task,code):
    db,meta = box.execute("retail",[action(task,code)])
    obj = db["orders"][task[0]]
    if meta["errors"] or obj["status"]!="pending (item modified)":
        raise ValueError("invalid tool call")
    return db


def audit():
    box,db=read()
    users=build(db)
    cases=[t for block in users for t in block]
    assert len({t[0] for t in cases})==len(cases)
    for t in cases:
        assert len({tuple(action(t,g)[1]["new_item_ids"]) for g in range(4)})==4
    for t in cases[:4]:
        for g in range(4):
            apply(box,t,g)
    return dict(pin=PIN,users=len(users),orders=len(cases),
                distribution=sorted(Counter(map(len,users)).items()),dry=min(4,len(cases))*4)


if __name__=="__main__":
    print(json.dumps(audit(),sort_keys=True,separators=(",",":")))
