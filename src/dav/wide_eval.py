"""Paired analysis including every graph, every leaf and all charged calls."""
from collections import defaultdict
from hashlib import sha256
from math import comb
from pathlib import Path
import json
import numpy as np

from .wide_bank import task,BATCH
from .commit_bank import key
from .wide_engine import index,run


def load(path):
    d=Path(path)
    m=json.loads((d/"manifest.json").read_text())
    s=json.loads((d/"summary.json").read_text())
    raw=(d/"panel.jsonl").read_bytes()
    assert sha256(raw).hexdigest()==m["sha256"]==s["sha256"]
    assert m["status"]=="complete" and m["gpu_bytes"]>0 and not (d/"errors.jsonl").stat().st_size
    rows=list(map(json.loads,raw.splitlines()))
    assert (m["seed"],len(rows))==BATCH[m["mode"]]
    assert len(rows)==m["completed"]==s["n"]==m["total"]
    assert m["requests"]==s["requests"]==sum(r["online_new"]+r["additional"] for r in rows)
    for i,r in enumerate(rows):
        t=task(m["mode"],i)
        assert all(t[k]==r[k] for k in t) and len(r["init"])==t["n"]
        assert t["budgets"] in m["budgets"]
        for z in r["init"]+r["table"]:
            role=z["role"]
            assert z["seed"]==key(r["case"],role,"D"+str(z["i"]),1 if role=="initial" else 2)
            assert z["invalid"]==int(z["value"] is None)
    return m,rows


def evaluate(t,r,names):
    old=[z["value"] for z in r["init"]]
    table=index(r["table"])
    a={}
    for name in names:
        if name in r.get("online",{}):
            a[name]=r["online"][name]
        else:
            a[name]=run(t,old,name,lambda *k:table[k])
    # No evaluation labels are given to the policy or used in candidate collection.
    truth=[]
    for i,(x,b,c) in enumerate(t["spec"]):
        truth.append((x if i==0 else truth[t["parent"][i]])*b+c)
    for u in a.values():
        u["bad"]=[j for j in t["leaves"] if u["final"][j]!=truth[j]]
        u["errors"]=len(u["bad"])
        u["success"]=int(not u["bad"])
        u["j"]=20*u["errors"]+.25*u["calls"]
        assert u["q"]<=t["budgets"][0] and u["w"]<=t["budgets"][1]
        assert len(set(map(tuple,u["requests"])))==u["calls"]==u["w"]+u["q"]
    base=a["initial"]
    leaf=a["leaf"]
    exposed=any(old[t["parent"][j]]!=truth[t["parent"][j]] for j in leaf["bad"])
    for u in a.values():
        u.update(saved=int(u["success"] and not base["success"]),
                 lost=int(base["success"] and not u["success"]),
                 damage=len(set(u["bad"])-set(base["bad"])),
                 missed=int(leaf["success"] and not u["success"]),
                 up=int(exposed and u["success"]))
    return dict(case=t["case"],n=t["n"],tier=t["tier"],topology=t["topology"],truth=truth,
                init_s=sum(z["seconds"] for z in r["init"]),eligible=int(exposed),
                order=r.get("order",[]),arms=a)


def summary(entries):
    count=len(entries)
    result={k:sum(v[k] for v in entries) for k in ("success","errors","saved","lost","damage",
            "missed","up","q","w","calls","tokens","writes","invalid")}
    for k in ("seconds","j","graph_s","service","model_s"):
        result[k]=sum(z[k] for z in entries)/count
    result["failure_rate"]=(count-result["success"])/count
    result["p95"]=float(np.quantile([v["seconds"] for v in entries],.95))
    result["online"]=sum(v["live"] for v in entries)
    return result


def bootstrap(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["n"],r["tier"],r["topology"]].append(i)
    g=np.random.default_rng(12231)
    return np.concatenate([g.choice(v,(10000,len(v))) for v in groups.values()],axis=1)


def upper(events,n):
    if events==n:
        return 1.
    lo,hi=0.,1.
    for _ in range(60):
        x=(lo+hi)/2
        if sum(comb(n,j)*x**j*(1-x)**(n-j) for j in range(events+1))>.05:
            lo=x
        else:
            hi=x
    return hi


def compare(a,b,ix):
    d={}
    for k in ("success","j","seconds","calls","errors","damage","writes","up"):
        x=np.array([u[k]-v[k] for u,v in zip(a,b)],float)
        ci=np.quantile(x[ix].mean(1),[.025,.975]).tolist()
        s=x if k in ("success","up") else -x
        d[k]=[float(x.mean()),*ci,int(sum(s>0)),int(sum(s==0)),int(sum(s<0))]
    w,_,l=d["success"][3:]
    d["p"]=min(1.,2*sum(comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))
    d["loss_upper"]=upper(l,len(a))
    d["pass_dev"]=bool(d["success"][1]>0 and l==0 and d["j"][0]<=0 and d["damage"][5]==0)
    d["efficiency"]=bool(all(u["live"] and v["live"] for u,v in zip(a,b)) and
        d["seconds"][2]<0 and d["success"][0]>=-.05 and d["loss_upper"]<.05 and
        d["damage"][0]<=0 and not any(u["lost"]>v["lost"] for u,v in zip(a,b)))
    return d
