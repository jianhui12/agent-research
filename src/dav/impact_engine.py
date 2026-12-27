"""A single staged union of all changed paths. No reference output enters the policy."""
from dataclasses import dataclass, replace
from copy import deepcopy
from importlib import import_module
from statistics import median
from time import monotonic

from .graph import DependencyGraph
from .impact_tasks import Tools,resolve,signature,request_key


@dataclass(frozen=True)
class Node:
    i: int
    leaf: bool
    alarm: bool
    choices: int
    count: int
    width: int
    loss: int
    uncovered: int
    downstream_alarm: int
    cost: float
    future_cost: float
    multiplier: int
    digits: int
    better: bool=False
    peers: int=0


def context(t,old,meta,i,covered):
    w=t["w"]
    leaf=i in t["leaves"]
    j=i-w if leaf else i
    targets=[j-w-1] if leaf else [a for a in range(w) if i in t["parents"][w+1+a]]
    fresh=set(targets)-covered
    unit=max(.001,median(z["cost"] for z in meta))
    return Node(i,leaf,meta[j]["alarm"],meta[j]["choices"],len(targets),w,
        sum(t["weight"][a] for a in targets),sum(t["weight"][a] for a in fresh),
        sum(meta[w+1+a]["alarm"] for a in targets),meta[j]["cost"]/unit,
        0. if leaf else sum(meta[w+1+a]["cost"]/unit for a in fresh),
        t["spec"][i][1] if t["family"]=="math" else 0,len(str(old[j])))


def policy(name):
    if name=="initial":
        return lambda z:False
    if name=="full":
        return lambda z:True
    if name=="leaf":
        return lambda z:z.leaf
    if name=="legacy":
        return lambda z:z.alarm or z.leaf
    return import_module(".impact"+str(int(name[1:])),__package__).probe


def index(tab):
    z={request_key(r):r for r in tab}
    assert len(z)==len(tab)
    return z


def materialize(t,old,out,writes):
    # Each join is a versioned binding of the full parent tuple. Leaf values are local ids.
    w=t["w"]
    def value(a,i):
        if i<=w:
            return a[i]
        if i<=2*w:
            return tuple(a[k] for k in t["parents"][i])
        return a[i-w]
    def ids(g,i):
        return [g.get_current_version("D"+str(k)).version_id for k in t["parents"][i]]
    def put(g,i,vals,root):
        label="D"+str(i)
        if root:
            g.add_node(label)
        vid=g.add_version(label,value(vals,i)).version_id
        g.record_execution("emit-"+vid,"ordered-join" if w<i<=2*w else "model",
            ids(g,i),[vid],metadata={"roles":t["parents"][i]})
    live=DependencyGraph()
    for i in range(t["n"]):
        put(live,i,old,True)
    staged=deepcopy(live)
    for i in sorted(writes):
        put(staged,i,out,False)
    staged.validate_graph()
    for i in range(t["n"]):
        v=staged.get_current_version("D"+str(i))
        assert v.value==value(out,i)
        assert list(staged.graph.predecessors(v.version_id))==ids(staged,i)
    assert len(staged.versions)==t["n"]+len(writes)
    live.__dict__.update(staged.__dict__)
    return live


def band_check(z,rows,old):
    # Local evidence about priority bands only. Never inspect or compare tags.
    bands={r[0]:("gold","red","blue").index(r[3]) for r in rows if r[1:3]==("E","open")}
    if old not in bands:
        return z
    rank=bands[old]
    return replace(z,better=any(b<rank for b in bands.values()),
                   peers=sum(b==rank for b in bands.values()))


def run(t,old,meta,name,lookup,live=False):
    probe=policy(name)
    start=monotonic()
    use_bands=name.startswith("v") and getattr(import_module(".impact"+name[1:],__package__),"use_bands",False)
    w=t["w"]
    tool=Tools(t)
    out=list(old)
    paid={}
    writes=set()
    touched=set()
    examined=[]
    def inspect(i):
        z=context(t,old,meta,i,touched)
        if use_bands and z.choices>1 and not z.alarm:
            j=i-w if z.leaf else i
            rows=tool.join(j,[old[p] for p in t["parents"][j]]) if z.leaf else tool.query(i,"")
            z=band_check(z,rows,old[j])
        return probe(z)
    def ask(*args):
        k=signature(*args)
        if k not in paid:
            paid[k]=lookup(*args)
            assert request_key(paid[k])==k
        return paid[k]
    try:
        for i in range(w+1):
            if not inspect(i):
                continue
            examined.append(i)
            y,_=resolve(t,i,[],tool,ask)
            if name=="full" or y!=old[i]:
                writes.add(i)
                out[i]=y
                touched.update(a for a in range(w) if i in t["parents"][w+1+a])
        for h,i in enumerate(t["leaves"]):
            if h not in touched and not inspect(i):
                continue
            examined.append(i)
            j=i-w
            xs=[out[z] for z in t["parents"][j]]
            joined=tool.join(j,xs)
            y,_=resolve(t,i,xs,tool,ask,joined=joined)
            if h in touched:
                writes.add(j)
            if h in touched or y!=old[j]:
                writes.add(i)
                out[j]=y
    finally:
        tool.close()
    stamp=monotonic()
    materialize(t,old,out,writes)
    elapsed=monotonic()-start
    graph_s=monotonic()-stamp
    requests=list(paid.values())
    service=sum(z["seconds"] for z in requests)
    q=sum(z["role"]!="a" for z in requests)
    assert len(examined)==len(set(examined))==len(paid)-q
    assert q<=t["budgets"][0] and len(examined)<=t["budgets"][1]
    return dict(final=out,examined=examined,changed=sorted(writes),merged=sorted(touched),
                requests=list(paid),calls=len(paid),q=q,w=len(examined),tools=tool.calls,
                tool_s=tool.seconds,graph_s=graph_s,writes=len(writes),service=service,
                seconds=elapsed+(0. if live else service),live=live,
                tokens=sum(z["input"]+z["output"] for z in requests),
                model_s=sum(z["model_s"] for z in requests),invalid=sum(z["invalid"] for z in requests))
