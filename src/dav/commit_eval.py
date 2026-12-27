"""Paired DAV terminal transactions, independent of model worker."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import comb
import json
from pathlib import Path
from time import monotonic

import numpy as np

from . import real_pilot as rp
from .commit_bank import LEAVES, key
from .commit_policy import View, propose, training

ORIGINAL = ("none","fast","local","guard","v77","stop")
CONTROLS = ORIGINAL + ("always_a","vote")


def load_panel(path):
    d = Path(path)
    m = json.loads((d/"manifest.json").read_text())
    data = (d/"panel.jsonl").read_bytes()
    summary = json.loads((d/"summary.json").read_text())
    assert m["status"]=="complete" and (d/"errors.jsonl").stat().st_size == 0
    assert sha256(data).hexdigest() == summary["sha256"] == m["sha256"]
    assert m["gpu_bytes"]>0 and m["model"]=="qwen3:8b"
    rows = list(map(json.loads,data.splitlines()))
    assert len(rows)==m["total"]==m["completed"]==summary["n"]
    for j,r in enumerate(rows):
        assert r["episode"]==j and r["case"]==m["seed"]*1000+j
        assert len(r["answers"])==len(LEAVES)
        for i,node in enumerate(LEAVES):
            item=r["panel"][node]
            assert item["old"]==r["base"]["none"]["final"][node]
            assert set(item["requests"])==set("qrab")
            for k,v in item["requests"].items():
                role={"r":"retry","q":"verify"}.get(k,k)
                assert v["seed"]==key(r["case"],role,node,1 if k=="q" else 2)
                assert v["invalid"]==int(v["value"] is None)
                assert v["seconds"]>=0
        assert r["base"]["none"]["errors"]==sum(r["panel"][k]["old"]!=y for k,y in zip(LEAVES,r["answers"]))
    return m,rows


def materialize(r, values):
    # Single-leaf transactions on an independent copy of the original DAG.
    s,c,_ = rp.task(0,r["case"])
    for j,value in enumerate(r["initial_values"]):
        s.graph.get_current_version(f"D{j}").value=value
    engine=rp.RecoveryEngine(s.graph,s.budgets,recovery_semantics="transactional",
                             success_uniform=lambda a,old:0.)
    for k,val in zip(LEAVES,values):
        if val==s.graph.get_current_version(k).value:
            continue
        v=s.current_version_id(k)
        tx=engine.recover(v,repair=lambda old:val,recompute=lambda node,inputs:val)
        assert tx.transaction_status=="committed" and tx.recovery_spent==1 and not tx.affected
        s.record_recovery(tx)
    return [s.graph.get_current_version(k).value for k in LEAVES]


def arm(r, name, train):
    initial=r["base"]["none"]["errors"]
    log=[]
    meta=[]
    changed=0
    if name in ORIGINAL:
        a = r["base"]["fast" if name=="stop" else name]
        errors=a["errors"]
        q,w=a["verify"],a["recover"]
        latency=a["seconds"]+a["planning_s"]
        tokens=a["input"]+a["output"]
        if name=="stop":
            spent=spent_q=0
            for e in a["actions"]:
                if e["act"]=="recover" and e["scope"]>1:
                    errors=e["prior"]
                    q,w=spent_q,spent-spent_q
                    # Prefix latency is not recorded in the historical summary.
                    latency=tokens=None
                    break
                spent_q+=int(e["act"]=="verify")
                spent+=int(e.get("spent",1))
    else:
        start=monotonic()
        view=View(r)
        values=propose(name,view,train)
        assert len(values)==3
        for i,v in enumerate(values):
            if v!=view.old[i]:
                assert v is not None and any(j==i and k!="q" and view.ask(i,k)==v for j,k in view.trace)
                changed+=1
        new=materialize(r,values)
        assert new==list(values)
        latency=monotonic()-start
        log=view.trace
        meta=view.info
        requests=view.cost()
        tokens=sum(x["input"]+x["output"] for x in requests)
        latency+=sum(x["seconds"] for x in requests)
        q=sum(k=="q" for _,k in log)
        w=len(log)-q
        errors=sum(y!=v for y,v in zip(r["answers"],new))
        meta=meta+[dict(output=new)]
    assert 0<=q<=5 and 0<=w<=10
    return dict(success=int(errors==0),saved=int(initial>0 and errors==0),
                lost=int(initial==0 and errors>0),errors=errors,
                j=20*errors+.25*(q+w),q=int(q),w=int(w),writes=changed,
                calls=int(q+w),tokens=tokens,seconds=None if latency is None else latency+r["initial"]["seconds"],
                requests=log,info=meta)


def metrics(recs):
    d={k:sum(x[k] for x in recs) for k in ("success","saved","lost","errors","q","w","writes","calls")}
    d["j"]=sum(x["j"] for x in recs)/len(recs)
    d["fail_rate"]=1-d["success"]/len(recs)
    d["p95"]=None if any(x["seconds"] is None for x in recs) else float(np.quantile([x["seconds"] for x in recs],.95))
    d["tokens"]=None if any(x["tokens"] is None for x in recs) else sum(x["tokens"] for x in recs)
    return d


def bootstrap(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["tier"],r["topology"]].append(i)
    rng=np.random.default_rng(10261)
    return np.concatenate([rng.choice(ii,(10000,len(ii))) for ii in groups.values()],axis=1)


def compare(a,b,idx):
    d={}
    for k in ("saved","lost","success","j","errors","calls"):
        x=np.array([u[k]-v[k] for u,v in zip(a,b)],float)
        ci=np.quantile(x[idx].mean(1),[.025,.975]).tolist()
        sign=x if k in ("saved","success") else -x
        d[k]=[float(x.mean()),*ci,int(sum(sign>0)),int(sum(sign==0)),int(sum(sign<0))]
    w,_,l=d["saved"][3:]
    d["p"]=min(1.,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    d["pass_dev"]=bool(d["saved"][1]>0 and l==0 and d["lost"][5]==0 and d["success"][0]>=0 and d["j"][0]<=0)
    return d

def supply(rows):
    totals=Counter()
    cross={k:Counter() for k in "abr"}
    for r in rows:
        missed=[]
        for i,node in enumerate(LEAVES):
            p=r["panel"][node]
            y=r["answers"][i]
            old=p["old"]
            options={k:p["requests"][k]["value"] for k in "abr"}
            if old!=y:
                missed.append([k for k,v in options.items() if v==y])
            for k,v in options.items():
                pair=("ok" if old==y else "bad")+"_"+("ok" if v==y else "bad")
                cross[k][pair]+=1
                if old==v and old!=y:
                    cross[k]["same_error"]+=1
        if missed:
            totals["failed"]+=1
            totals["possible"]+=int(all(missed))
            for k in "abr":
                totals[k]+=int(all(k in w for w in missed))
    return dict(totals=totals,cross=cross)


def evaluate(rows, calibration, names, base, target):
    training_rows=training(calibration)
    scores={u:[] for u in names}
    details=[]
    for r in rows:
        fold=[z for case,z in training_rows if case!=r["case"]]
        row={}
        for name in names:
            a=arm(r,name,fold)
            scores[name].append(a)
            row[name]=a
        details.append(dict(case=r["case"],tier=r["tier"],arms=row))
    idx=bootstrap(rows)
    stats={k:metrics(v) for k,v in scores.items()}
    pairs={k:compare(scores[target],scores[k],idx) for k in names if k!=target}
    by_tier={}
    for tier in sorted({r["tier"] for r in rows}):
        chosen=[i for i,r in enumerate(rows) if r["tier"]==tier]
        by_tier[tier] = dict(n=len(chosen),arms={u:metrics([v[i] for i in chosen])
                                              for u,v in scores.items()})
    assert all(a["success"]==stats["none"]["success"]+a["saved"]-a["lost"] for a in stats.values())
    return dict(n=len(rows),base=base,target=target,arms=stats,paired=pairs,by_tier=by_tier,
                supply=supply(rows)),details
