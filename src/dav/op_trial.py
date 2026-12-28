"""Live tau-bench. A fresh Env per arm, no cached environment trajectory."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter,time
import json
import os
import re
import numpy as np

from .live_env import environment,load
from .op_sample import SEED,splits
from .live_run import approval_flag,executable,paired
from .op_policy import build
from .live_pool import clients,request
from .live_agent import Agent,affirmative,compact,say,TRANSFER
from .tau_bank import dump,revision
from .tau_tasks import PIN,seed,WRITES

BUDGET=20.
STEPS=18


class Expired(Exception):
    pass


class Meter:
    def __init__(self,models,task,cache):
        self.models=models
        self.task=task
        self.cache=cache
        self.charged=0.
        self.count=Counter()
        self.calls=[]
        self.t0=perf_counter()

    def elapsed(self):
        return perf_counter()-self.t0+self.charged

    def left(self):
        return BUDGET-self.elapsed()

    def __call__(self,role,model,messages,limit,fmt):
        if self.left()<=0:
            raise Expired
        i=self.count[role]
        self.count[role]+=1
        req=request(model,messages,seed(SEED,self.task,role,i),limit,fmt)
        h=sha256(compact(req).encode()).hexdigest()
        file=self.cache/h if self.cache else None
        cached=bool(file and file.exists())
        if cached:
            rec=json.loads(file.read_text())
            self.charged+=rec["seconds"]
        else:
            t=perf_counter()
            raw=self.models[model].api("/api/chat",req,timeout=150)
            rec=dict(text=raw["message"]["content"].strip(),seconds=perf_counter()-t,
                     tokens=raw.get("prompt_eval_count",0),output=raw.get("eval_count",0),
                     end=raw.get("done_reason",""))
            if file:
                with file.open("x") as f:
                    f.write(compact(rec))
        self.calls.append(dict(role=role,model=model,request=h,cached=cached,seed=req["options"]["seed"],
                               **{k:v for k,v in rec.items() if k!="text"}))
        if self.left()<=0:
            raise Expired
        return rec["text"]


def episode(task,arm,models,cache):
    from tau_bench.types import Action
    meter=Meter(models,task["id"],cache)
    env=environment(task,meter)
    agent=build(arm,env.tools_info,env.wiki,meter)
    hist=[]
    writes=flagged=errors=0
    reward=0
    reason="steps"
    try:
        hist.append(("customer",env.reset(task["index"]).observation))
        for j in range(STEPS):
            a=executable(agent.run(hist,meter.left))
            if meter.left()<=0:
                raise Expired
            if a["name"] in WRITES:
                writes+=1
                flagged+=int(not approval_flag(hist))
            hist.append(("agent",a))
            response=env.step(Action(**a))
            obs=response.observation
            if a["name"]!="respond" and obs.lower().startswith("error"):
                errors+=1
            hist.append(("customer" if a["name"]=="respond" else "tool",obs))
            if meter.left()<0:
                raise Expired
            if response.done:
                reward=int(response.reward==1.)
                reason="transfer" if a["name"]==TRANSFER else "stop"
                break
    except Expired:
        reason="timeout"
    elapsed=meter.elapsed()
    if elapsed>BUDGET:
        reason="timeout"
        reward=0
    review=meter.count["judge"]+meter.count["propose"]
    assert review<=2
    return dict(y=reward,s=elapsed,reason=reason,steps=sum(q=="agent" for q,_ in hist),
                trace=getattr(agent,"trace",[]),
                writes=writes,flagged=flagged,errors=errors,review=review,invalid=agent.invalid,
                event=agent.event,calls=meter.calls,hist=hist)


def summarize(rows,arms):
    n=len(rows)
    assert len({r["group"] for r in rows})==n
    weights=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=5000)/n
    def data(a):
        return [r["arms"][a] for r in rows]
    def ys(a,t=BUDGET):
        return [int(e["s"]<=t and e["y"]) for e in data(a)]
    rep={}
    for a in arms:
        col=data(a)
        y=ys(a)
        wd=paired(y,ys("plain"),weights)
        lengths=[e["s"] for e in col]
        rep[a]=dict(ok=sum(y),fail=n-sum(y),rescued=wd[0],harm=wd[2],
                    avg=round(float(np.mean(lengths)),4),p95=round(float(np.quantile(lengths,.95)),4),
                    timeout=sum(e["reason"]=="timeout" for e in col),half=sum(ys(a,BUDGET/2)),
                    reasons=dict(Counter(e["reason"] for e in col)),
                    changed=sum(int(bool(e["event"] and e["event"]["changed"])) for e in col),
                    requests=sum(len(e["calls"]) for e in col),
                    cached=sum(z["cached"] for e in col for z in e["calls"]),
                    invalid_alt=sum(bool(e["event"] and e["event"]["alt"] is None) for e in col),
                    invalid_vote=sum(bool(e["event"] and e["event"]["vote"]<0) for e in col),
                    **{k:sum(e[k] for e in col) for k in ("review","flagged","writes","invalid","errors")})
    target=arms[-1]
    eq={}
    for a in arms[:-1]:
        pairs=[(x["y"],y["y"]) for x,y in zip(data(target),data(a)) if x["review"]==y["review"]]
        eq[a]=[sum(x>y for x,y in pairs),sum(x==y for x,y in pairs),sum(x<y for x,y in pairs)]
    return dict(n=n,arms=rep,vs={a:paired(ys(target),ys(a),weights) for a in arms[:-1]},
                same_count=eq,half_vs={a:paired(ys(target,BUDGET/2),ys(a,BUDGET/2),weights) for a in arms[:-1]})


def main():
    p=ArgumentParser()
    for k in ("root","pool","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--cache",type=Path)
    p.add_argument("--phase",choices=["smoke","dev","hold"],required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--freeze",type=Path)
    a=p.parse_args()
    if a.phase=="hold":
        assert not a.cache and a.n==20
        cfg=json.loads(a.freeze.read_text())
        assert cfg["k"]==2 and cfg["steps"]==18 and cfg["arms"]==a.arms and cfg["seed"]==SEED and cfg["T"]==BUDGET
    if a.cache:
        a.cache.mkdir(exist_ok=True)
    arms=a.arms
    assert "plain" in arms and len(arms)==len(set(arms))
    tasks=splits(a.root)[a.phase][:a.n]
    assert len(tasks)==a.n
    workers=clients(a.pool)
    pool=json.loads((a.pool/"pool.json").read_text())
    a.out.mkdir()
    t0=time()
    m=dict(commit=revision(),pid=os.getpid(),seed=SEED,source=PIN,arms=arms,
           phase=a.phase,total=len(tasks),done=0,start=t0,models=pool["models"],
           tasks=tasks,deadline=BUDGET,steps=STEPS,k=2,cache=str(a.cache))
    dump(a.out/"manifest.json",m)
    rows=[]
    with (a.out/"panel.jsonl").open("x") as panel,(a.out/"errors.jsonl").open("x") as err:
        for task in tasks:
            order=list(arms)
            Random(seed(SEED,task["id"],"order")).shuffle(order)
            row=dict(**task,arms={},order=order)
            for arm in order:
                try:
                    e=episode(task,arm,workers,a.cache)
                except Exception as exc:
                    print(compact(dict(id=task["id"],arm=arm,error=type(exc).__name__)),file=err,flush=True)
                    raise
                row["arms"][arm]=e
                print(len(rows)+1,arm,e["reason"],e["y"],round(e["s"],2),e["review"],e["writes"],e["errors"],flush=True)
            rows.append(row)
            print(compact(row),file=panel,flush=True)
            m["done"]+=1
            dump(a.out/"manifest.json",m)
    report=summarize(rows,arms)
    catalog=load(a.root)["retail/train"]
    for arm in arms:
        stats=Counter()
        for row in rows:
            task=catalog[row["index"]]
            e=row["arms"][arm]
            ref=[u for u in task.actions if u.name in WRITES]
            ids={u.kwargs.get("order_id") for u in ref}
            h=e["hist"]
            hit=False
            for i,(role,x) in enumerate(h[:-1]):
                if role=="agent" and x["name"]=="get_order_details" and h[i+1][0]=="tool":
                    if h[i+1][1].startswith("{") and isinstance(x["kwargs"].get("order_id"),str) and x["kwargs"]["order_id"] in ids:
                        hit=True
            stats["found"]+=hit
            stats["attempt"]+=e["writes"]>0
            stats["at15"]+=int(e["s"]<=15 and e["y"])
            for t in e["trace"]:
                stats[t["kind"]]+=1
        report["arms"][arm]["diag"]=dict(stats)
    m["wall"]=time()-t0
    dump(a.out/"manifest.json",m)
    dump(a.out/"summary.json",report)
    print("DONE",m["done"],round(m["wall"],3))


if __name__=="__main__":
    main()
