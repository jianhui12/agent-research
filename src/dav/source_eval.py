"""Materialize each admitted closure on a DAV graph, then score all tasks."""
from collections import defaultdict
from hashlib import sha256
from math import comb
from pathlib import Path
from time import monotonic
import json

import numpy as np
from . import real_pilot as rp
from .commit_bank import key
from .source_bank import SIZE, SEED, structure
from .source_policy import plan


def load(path):
    d=Path(path)
    m=json.loads((d/"manifest.json").read_text())
    data=(d/"panel.jsonl").read_bytes()
    a=json.loads((d/"summary.json").read_text())
    assert m["status"]=="complete" and (d/"errors.jsonl").stat().st_size==0
    assert sha256(data).hexdigest()==m["sha256"]==a["sha256"]
    assert m["model"]=="qwen3:8b" and m["gpu_bytes"]>0 and m["budgets"]==[5,10]
    assert m["seed"]==SEED[m["mode"]] and m["requests"]==a["requests"]
    rows=list(map(json.loads,data.splitlines()))
    assert len(rows)==SIZE[m["mode"]]==a["n"]==m["completed"]==m["total"]
    for ep,r in enumerate(rows):
        assert r["case"]==m["seed"]*1000+ep and r["episode"]==ep
        for i,items in enumerate(r["table"]):
            inputs={r["oldx"][i]}
            if i:
                inputs.update(t["value"] for t in r["table"][r["parent"][i]] if t["value"] is not None)
            assert len(items)==len(inputs) and {t["x"] for t in items}==inputs
            assert all(t["seed"]==key(r["case"],"a","D"+str(i)) for t in items)
            assert all(t["prompt"].startswith("Compute "+str(t["x"])+" * ") for t in items)
        for k,z in r["checks"].items():
            assert z["seed"]==key(r["case"],"verify","D"+k,1)
    return m,rows


def materialize(r,v,values,shadow):
    s,_,_=rp.task(0,r["case"])
    assert structure(s)==r["parent"]
    def curr(i):
        return s.graph.get_current_version("D"+str(i))
    for i,y in enumerate(v.old):
        curr(i).value=y
    engine=rp.RecoveryEngine(s.graph,s.budgets,recovery_semantics="transactional",
                             success_uniform=lambda a,old:0.)
    writes=0
    def commit(i,desired):
        def recompute(node,inputs):
            j=int(node[1:])
            assert inputs[0].value==desired[v.parent[j]]
            return desired[j]
        tx=engine.recover(s.current_version_id("D"+str(i)),
                          repair=lambda old:desired[i],recompute=recompute)
        assert tx.transaction_status=="committed" and tx.recovery_spent==len(v.closure(i))
        s.record_recovery(tx)
        return tx.recovery_spent
    for i in range(4,7):
        if v.prefix[i]!=v.old[i]:
            writes+=commit(i,v.prefix)
    if not shadow:
        for i in v.accepted:
            writes+=commit(i,values)
    final=[curr(i).value for i in range(7)]
    assert final==(v.prefix if shadow else values)
    for i in range(1,7):
        p,=rp.parents(s,s.current_version_id("D"+str(i)))
        assert p is curr(v.parent[i])
    return final,writes


def arm(r,name,shadow=False):
    start=monotonic()
    v,values=plan(r,name,shadow)
    final,writes=materialize(r,v,values,shadow)
    trace,requests=v.billing()
    sec=monotonic()-start+sum(a["seconds"] for a in requests)+r["initial"]["seconds"]
    q=sum(k=="q" for k,_,_ in trace)
    w=len(trace)-q
    assert q<=5 and w<=10 and writes<=10
    bad=[j for j in range(4,7) if final[j]!=r["truth"][j]]
    return dict(success=int(not bad),errors=len(bad),bad=bad,j=20*len(bad)+.25*(q+w),
                q=q,w=w,calls=q+w,writes=writes,tokens=sum(a["input"]+a["output"] for a in requests),
                seconds=sec,requests=trace,final=final,tried=v.tried,rejected=v.rejected,
                accepted=[] if shadow else v.accepted)


def evaluate(r,names,target):
    a={k:arm(r,k) for k in names}
    a["shadow"]=arm(r,target,True)
    assert a["shadow"]["requests"]==a[target]["requests"]
    b=a["v103"]
    assert a["shadow"]["final"]==b["final"]
    up=any(b["final"][p]!=r["truth"][p] for p in (r["parent"][j] for j in b["bad"]))
    old=a["none"]
    for entry in a.values():
        entry.update(up=int(up and entry["success"]),saved=int(not old["success"] and entry["success"]),
                     lost=int(old["success"] and not entry["success"]),
                     kept=int(not old["success"] and b["success"] and entry["success"]),
                     missed=int(b["success"] and not entry["success"]),
                     fixed=len(set(b["bad"])-set(entry["bad"])),
                     damaged=len(set(entry["bad"])-set(b["bad"])))
    return dict(case=r["case"],topology=r["topology"],tier=r["tier"],eligible=int(up),arms=a)


def metrics(recs):
    d={k:sum(x[k] for x in recs) for k in ("success","up","saved","lost","kept","missed",
        "fixed","damaged","errors","q","w","writes","calls","tokens")}
    d["j"]=sum(x["j"] for x in recs)/len(recs)
    d["fail_rate"]=1-d["success"]/len(recs)
    d["p95"]=float(np.quantile([x["seconds"] for x in recs],.95))
    d["interventions"]=sum(bool(x["accepted"]) for x in recs)
    return d


def bootstrap(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["tier"],r["topology"]].append(i)
    rng=np.random.default_rng(11231)
    return np.concatenate([rng.choice(ii,(10000,len(ii))) for ii in groups.values()],axis=1)


def compare(a,b,idx):
    d={}
    for k in ("up","saved","lost","success","j","errors","calls"):
        x=np.array([u[k]-v[k] for u,v in zip(a,b)],float)
        ci=np.quantile(x[idx].mean(1),[.025,.975]).tolist()
        sign=x if k in ("up","saved","success") else -x
        d[k]=[float(x.mean()),*ci,int(sum(sign>0)),int(sum(sign==0)),int(sum(sign<0))]
    w,_,l=d["up"][3:]
    d["p"]=min(1.,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    d["pass_dev"]=bool(d["up"][1]>0 and d["success"][5]==0 and d["success"][0]>=0
        and d["j"][0]<=0 and d["lost"][5]==0 and not any(x["missed"] for x in a))
    return d
