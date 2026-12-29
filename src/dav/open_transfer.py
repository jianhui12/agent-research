"""交叉回放两种换货求解器，并压力测试正式披露。绝不续写模型对话。"""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import json

from .intent_chain import trajectory
from .intent_replay import challenge
from .intent_scope import ticket, valid
from .live_env import load
from .op_policy import WRITES
from .open_joint import make as make38
from .open_policy import make as make37
from .open_sample import study
from .open_space import EXCHANGE
from .suffix_audit import observations, require
from .tx_audit import replay
from .tx_policy import key


def stress(h,t):
    counts = challenge(h,t)
    yes = h+[("agent",t["ask"]),("customer","Yes.")]
    stale = yes+[("agent",t["ask"]),("customer","Yes.")]
    changed = deepcopy(t)
    changed["action"]["kwargs"]["order_id"]="#W0000000000"
    counts.update(stale_accepted=int(valid(stale,t)),changed_order_accepted=int(valid(yes,changed)))
    return counts


def issued(e):
    h,cand,_,_ = observations(e)
    c = Counter()
    for ev in e["trace"]:
        if ev["kind"] not in ("disclose","redisclose") or ev["index"]>=len(h):
            continue
        i = ev["index"]
        a, = [a for j,src,a in cand if j==i and src=="plan"]
        t = ticket(h[:i],a,ev.get("form","full"))
        require(t and h[i]==("agent",t["ask"]) and t["scope"]==ev["version"])
        c.update(stress(h[:i],t))
    return c


def crossed(e, owner, ref):
    """仅在两臂本身有空间日志的前缀比较。需要进一步查工具记为不可见。"""
    h,cand,_,_ = observations(e)
    spaces = [x for x in e["trace"] if x["kind"]=="space"]
    c = Counter(n=1, spaces=len(spaces), empty_history=int(not spaces))
    hits = set()
    for x in spaces:
        i = x["index"]
        by = {}
        for v,factory in (("v37",make37),("v38",make38)):
            z = factory(v, [], "", None).plan(h[:i],x["prior"])
            options = set(map(key,z["choices"]))
            if owner==v:
                require(options==set(map(key,x["choices"])) and not z["read"])
            if z["read"]:
                c[v+"_needs_read"] += 1
            by[v] = key(ref) in options
            if by[v]:
                hits.add(v)
        c["at_"+("both" if all(by.values()) else next((k for k,v in by.items() if v),"neither"))] += 1
    c["users_"+("both" if len(hits)==2 else next(iter(hits),"neither"))] += 1
    for v in ("v37","v38"):
        c[v+"_users"] += int(v in hits)
    strict = trajectory(e,[ref])["strict"]
    c.update(strict=strict, exact_draft=int(any(key(a)==key(ref) for i,s,a in cand if s!="attempt")),
             strict_from_any_pool=int(owner in hits and strict))
    return c


def collect():
    root = Path("results/external_tau_59a200c")
    rows = {}
    ledgers = {}
    for name in ("oi37","oi38"):
        rows[name],_,ledgers[name] = replay(Path("results/dav_live_"+name),"dev",study(root,name))
    cat = load(root)["retail/train"]
    same, edits, cross = Counter(), defaultdict(Counter), defaultdict(Counter)
    require(len(rows["oi37"])==len(rows["oi38"]))
    for r,t in zip(rows["oi37"],rows["oi38"]):
        require(r["index"]==t["index"] and r["group"]==t["group"])
        ref, = [dict(name=a.name,kwargs=a.kwargs) for a in cat[t["index"]].actions if a.name in WRITES]
        for v in ("plain","v35","v37"):
            x,y = r["arms"][v],t["arms"][v]
            same[v+"_history"] += int(x["hist"]==y["hist"])
            same[v+"_official"] += int(x["y"]==y["y"])
            same[v+"_strict"] += int(trajectory(x,[ref])["strict"]==trajectory(y,[ref])["strict"])
        for row,arm,label in ((r,"v37","oi37_v37"),(t,"v37","oi38_v37"),(t,"v38","oi38_v38")):
            e = row["arms"][arm]
            edits[label].update(issued(e))
            if ref["name"]==EXCHANGE:
                cross[label].update(crossed(e,arm,ref))
    return dict(ledgers=ledgers,same=same,exchange=cross,artificial=edits)


if __name__=="__main__":
    print(json.dumps(collect(),allow_nan=False))
