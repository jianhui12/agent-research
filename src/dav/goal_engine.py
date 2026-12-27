"""Topological recovery, measured service costs and atomic version validation."""
from dataclasses import replace
from importlib import import_module
from statistics import median
from time import monotonic
from .impact_engine import context,materialize
from .impact141 import probe
from .goal_tasks import top


def run(t,initial,name,pay):
    dense=name.startswith("all")
    direct=name=="symbolic"
    legacy=name=="v141"
    policy=import_module(".goal"+("142" if direct or legacy else name.lstrip("vall")),__package__)
    started=monotonic()
    w=t["w"];old=initial["old"];meta=initial["meta"]
    out=list(old);covered=set();writes=set();events=[]
    unit=max(.001,median(m["cost"] for m in meta))
    belief=[.70 if m["alarm"] or m["better"] else 1/m["peers"] for m in meta]
    certified=policy.certificates(t,initial) if hasattr(policy,"certificates") else set()
    for j in certified:
        belief[j]=1.
    for i in list(range(w+1))+t["leaves"]:
        leaf=i>w
        j=i-w if leaf else i
        forced=leaf and j-w-1 in covered
        m=meta[j]
        z=replace(context(t,old,meta,i,covered),better=m["better"],peers=m["peers"])
        reachable=[] if leaf else [w+1+h for h in range(w)
                    if i in t["parents"][w+1+h] and h not in covered]
        p=dict(certified=j in certified and not forced,prior=belief[:j],later=belief[j+1:],rest=[v for u,v in enumerate(belief) if u!=j],tool=m["tool"]/unit,
               tool_future=sum(meta[u]["tool"]/unit for u in reachable),
               exposed=[belief[u] for u in reachable])
        audit=dict(i=i,forced=forced,before=belief[j],tied=z.peers>1)
        audit["take"]=take=bool(forced or direct or dense or
                    (probe(z) if legacy else policy.trigger(z,p)))
        audit.update({k:v for k,v in p.items() if k not in ("rest","exposed","prior","later")})
        events.append(audit)
        if not take:
            continue
        ps=[out[k] for k in t["parents"][j]] if leaf else []
        rows=pay.get(i,ps,"tool")["value"]
        answers=[]
        def ask(role,text):
            val=pay.get(i,ps,role,text)["value"]
            answers.append([role,val])
            return val
        prev=old[j] if not forced else None
        if direct:
            value=min(top(rows),key=lambda r:r[4])[0]
        else:
            value=policy.resolve(rows,ask,prev)
            assert 1<=len(answers)<=3
        audit.update(ps=ps,answers=answers,chosen=value)
        out[j]=value
        best=top(rows)
        belief[j]=0. if value not in [r[0] for r in best] else 1. if len(best)==1 else .70
        if dense or direct or forced or old[j]!=value:
            writes.add(i)
            if leaf and (forced or dense or direct):
                writes.add(j)
        if not leaf and old[j]!=value:
            for h in range(w):
                if i in t["parents"][w+1+h]:
                    covered.add(h)
                    belief[w+1+h]=.70
    stamp=monotonic()
    materialize(t,old,out,writes)
    graph_s=monotonic()-stamp
    elapsed=monotonic()-started+pay.extra-pay.loader_s
    stats=pay.stats()
    count=sum(z["take"] for z in events)
    assert count==stats["tools"]<=t["budgets"][1]
    q=0 if direct else stats["calls"]-count
    assert 0<=q<=t["budgets"][0]
    return dict(**stats,events=events,final=out,merged=sorted(covered),seconds=elapsed,
        graph_s=graph_s,writes=len(writes),w=count,q=q)
