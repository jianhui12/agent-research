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
from .tx_sample import SEED,splits
from .live_run import approval_flag,executable,paired
from .tx_policy import build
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
        # Branch records and shares timed-out completions before checking its deadline.
        return rec["text"]


def digest(x):
    return sha256(compact(x).encode()).hexdigest()


class Tape:
    """One realized conditional tree per customer. Never shared across holdout users."""
    def __init__(self):
        self.outputs={}
        self.clocks={}
        self.states={}


class Branch(Meter):
    def __init__(self,models,task,cache,tape,fresh):
        super().__init__(models,task,cache)
        self.tape=tape
        self.fresh=fresh
        self.path=digest([task,SEED])
        self.nodes=[]
        self.state=None
        self.adjust=0.

    def sync(self,label):
        # Charge the first measured duration of an identical prefix, including tools.
        observed=self.elapsed()
        timepoint=self.tape.clocks.setdefault((self.path,label),observed)
        self.charged+=timepoint-observed
        self.adjust+=timepoint-observed
        return timepoint

    def node(self,kind,payload):
        prev=self.path
        self.path=digest([prev,kind,payload])
        self.nodes.append([kind,prev,digest(payload),self.state])

    def checkpoint(self,env,h,agent,refresh=False):
        start=perf_counter()
        if refresh:
            self.db=digest(env.data)
        state=digest([self.db,env.user.messages,h,dict(self.count)])
        assert self.tape.states.setdefault(self.path,state)==state
        internal=digest([getattr(agent,"ticket",None),getattr(agent,"deferred",None),
                         sorted(getattr(agent,"sent",set())),agent.event and agent.event["chosen"],
                         agent.memory() if hasattr(agent,"memory") else None])
        self.charged-=perf_counter()-start
        t=self.sync("decision")
        self.state=[state,internal,round(BUDGET-t,6),getattr(self,"limit",STEPS)-len(h)//2,
                    2-self.count["judge"]-self.count["propose"]]
        if self.fresh and len(h)>=3 and h[-2][1]["name"]=="get_order_details" and h[-1][1].startswith("{"):
            self.node("independent","aa" if self.fresh is True else self.fresh)
            self.fresh=False

    def __call__(self,role,model,messages,limit,fmt):
        i=self.count[role]
        req=request(model,messages,seed(SEED,self.task,role,i),limit,fmt)
        self.node(role,digest(req))
        self.sync("start")
        if self.left()<=0:
            raise Expired
        table=self.tape.outputs
        if self.path in table:
            val,c=table[self.path]
            self.count[role]+=1
            self.calls.append(dict(c,shared=True,cached=False))
            self.charged+=c["seconds"]
        else:
            val=super().__call__(role,model,messages,limit,fmt)
            c=self.calls[-1]
            c.update(shared=False,answer=digest(val))
            table[self.path]=val,c
        self.path=digest([self.path,digest(val)])
        self.sync("reply")
        if self.left()<=0:
            raise Expired
        return val


def episode(task,arm,models,cache,tape,suffix=False,limit=STEPS):
    from tau_bench.types import Action
    fresh=arm.startswith("fresh_")
    meter=Branch(models,task["id"],cache,tape,arm if fresh and suffix else fresh)
    if type(limit) is not int or limit not in (10,STEPS):
        raise ValueError("unexpected step limit")
    meter.limit=limit
    env=environment(task,meter)
    agent=build(arm.split("_")[-1],env.tools_info,env.wiki,meter)
    agent.limit=limit
    if suffix:
        agent.audit_candidates=True
        agent.trace=[]
    hist=[]
    writes=flagged=errors=0
    reward=0
    reason="steps"
    try:
        hist.append(("customer",env.reset(task["index"]).observation))
        for j in range(limit):
            meter.checkpoint(env,hist,agent,j==0 or hist[-2][1]["name"] in WRITES)
            a=executable(agent.run(hist,meter.left))
            meter.node("action",a)
            meter.sync("dispatch")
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
            meter.path=digest([meter.path,obs,response.done,response.reward])
            meter.sync("step")
            if meter.left()<0:
                raise Expired
            if response.done:
                reward=int(response.reward==1.)
                reason="transfer" if a["name"]==TRANSFER else "stop"
                break
    except Expired:
        reason="timeout"
    elapsed=meter.sync("terminal")
    if elapsed>BUDGET:
        reason="timeout"
        reward=0
    review=meter.count["judge"]+meter.count["propose"]
    assert review<=2
    return dict(y=reward,s=elapsed,reason=reason,steps=sum(q=="agent" for q,_ in hist),
                nodes=meter.nodes,clock_adjust=meter.adjust,path=meter.path,trace=getattr(agent,"trace",[]),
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
    p.add_argument("--suffix",action="store_true")
    p.add_argument("--intent",action="store_true")
    p.add_argument("--freeze",type=Path)
    a=p.parse_args()
    if a.phase=="hold":
        assert not a.cache and a.n==36
        cfg=json.loads(a.freeze.read_text())
        assert cfg["k"]==2 and cfg["steps"]==18 and cfg["arms"]==a.arms and cfg["seed"]==SEED and cfg["T"]==BUDGET
    if a.cache:
        a.cache.mkdir(exist_ok=True)
    arms=a.arms
    assert "plain" in arms and len(arms)==len(set(arms))
    single=a.intent and arms[-1]=="v33"
    batch = a.out.name.removeprefix("dav_live_").removesuffix("_smoke")
    conflict = a.intent and batch in ("mc34","mc35","mc36")
    opened = a.intent and batch in ("oi37","oi38","oi39")
    linked = a.intent and batch in ("lk39","lk39r","lk39r2","lk40","pre41","rev41","pre42","pre43","choice44","extra44","fresh45","proof46","lattice47","field48","closure49")
    choice = linked and batch in ("choice44","extra44","fresh45","proof46","lattice47","field48","closure49")
    if linked:
        if choice and batch=="closure49":
            from .lattice_close import study, PANEL_SEED, ARMS, labels, summary as choice_summary
        elif choice and batch=="field48":
            from .lattice_field import study, PANEL_SEED, ARMS, labels, summary as choice_summary
        elif choice and batch=="lattice47":
            from .lattice_panel import study, PANEL_SEED, ARMS, labels, summary as choice_summary
        elif choice and batch=="proof46":
            from .choice_proof import study, PANEL_SEED, ARMS, labels, summary as choice_summary
        elif choice and batch=="fresh45":
            from .choice_fresh import study, PANEL_SEED, ARMS, labels, summary as choice_summary
        elif choice and batch=="extra44":
            from .choice_extra import study, PANEL_SEED, ARMS, labels, summary as choice_summary
        elif choice:
            from .choice_panel import study, PANEL_SEED, ARMS, labels, summary as choice_summary
        elif batch=="pre43":
            from .pre_final import study, PANEL_SEED, ARMS
        elif batch=="pre42":
            from .pre_next import study, PANEL_SEED, ARMS
        elif batch=="rev41":
            from .pre_study import revision as study, PANEL_SEED, REV_ARMS as ARMS
        elif batch=="pre41":
            from .pre_study import study, PANEL_SEED, ARMS
        elif batch=="lk40":
            from .link_follow import study, PANEL_SEED, ARMS
        else:
            from .link_sample import study, PANEL_SEED, ARMS
        if a.phase not in ("smoke","dev") or a.cache or a.suffix or arms!=ARMS:
            raise ValueError("unregistered timing panel")
        tasks=study(a.root,batch)[a.phase]
    elif opened:
        from .open_sample import study, PANEL_SEED
        if a.phase not in ("smoke","dev") or a.cache or a.suffix or arms[-1] not in ("v37","v38"):
            raise ValueError("unregistered open study")
        tasks=study(a.root,batch)[a.phase]
    elif a.intent:
        from .intent_sample import splits as intent_splits, PANEL_SEED
        if a.suffix or a.cache or (a.phase, a.n) not in {("smoke",1), ("dev",12)}:
            raise ValueError("intent requires fresh smoke or development")
        if conflict:
            from .conflict_sample import study
            if not arms[-1] in ("v34","v35"):
                raise ValueError("unknown conflict target")
            tasks=study(a.root,batch)[a.phase]
        elif any(arm.endswith(("34","35")) for arm in arms):
            raise ValueError("conflict requires a registered output directory")
        elif single:
            from .intent_single import study
            tasks=study(a.root,"ic33")[a.phase]
        else:
            if any(arm.endswith("33") for arm in arms):
                raise ValueError("single study requires v33 as last arm")
            tasks=intent_splits(a.root)[a.phase]
    elif a.suffix:
        from .suffix_sample import splits as new_splits,PANEL_SEED
        if a.phase=="hold" or a.cache or not 0<a.n<=12:
            raise ValueError("suffix pilot requires uncached development or smoke")
        tasks=new_splits(a.root)[a.phase][:a.n]
    else:
        tasks=splits(a.root)[a.phase][:a.n]
    assert len(tasks)==a.n
    workers=clients(a.pool)
    pool=json.loads((a.pool/"pool.json").read_text())
    a.out.mkdir()
    t0=time()
    m=dict(commit=revision(),pid=os.getpid(),seed=SEED,source=PIN,arms=arms,
           phase=a.phase,total=len(tasks),done=0,start=t0,models=pool["models"],
           tasks=tasks,deadline=BUDGET,steps=STEPS,k=2,cache=str(a.cache))
    if a.intent:
        m.update(candidate_log=1,panel_seed=PANEL_SEED,study=batch if (linked or opened or conflict) else ("intent33" if single else "intent31"))
    elif a.suffix:
        m.update(candidate_log=1,panel_seed=PANEL_SEED)
    if linked and batch=="pre41":
        from .pre_panel import summary as pre_summary
        m["pre41"] = pre_summary(a.root)
    if linked and batch=="rev41":
        from .pre_revision import summary as rev_summary
        m["rev41"] = rev_summary(a.root)
    if linked and batch=="pre42":
        from .pre_next import summary as new_summary
        m["pre42"] = new_summary(a.root)
    if linked and batch=="pre43":
        from .pre_final import summary as final_summary
        m["pre43"] = final_summary(a.root)
    if choice:
        m[batch] = choice_summary(a.root)
        allocation = labels(a.root)
    dump(a.out/"manifest.json",m)
    rows=[]
    with (a.out/"panel.jsonl").open("x") as panel,(a.out/"errors.jsonl").open("x") as err:
        for task in tasks:
            order=list(arms)
            Random(seed(SEED,task["id"],"order")).shuffle(order)
            row=dict(**task,arms={},order=order)
            tape=Tape()
            for arm in order:
                try:
                    limit = 10 if choice and a.phase=="dev" and allocation[task["index"]]["tight"] else STEPS
                    e=episode(task,arm,workers,a.cache,tape,a.suffix or a.intent,limit)
                    if choice:
                        e["limit"]=limit
                except Exception as exc:
                    print(compact(dict(id=task["id"],arm=arm,error=type(exc).__name__)),file=err,flush=True)
                    raise
                row["arms"][arm]=e
                print(len(rows)+1,arm,e["reason"],e["y"],round(e["s"],2),e["review"],e["writes"],e["errors"],flush=True)
            for arm in arms:
                if arm.startswith("clone_"):
                    q,r=row["arms"][arm],row["arms"][arm[6:]]
                    assert all(q[k]==r[k] for k in ("y","path","hist","s","review","reason"))
            rows.append(row)
            print(compact(row),file=panel,flush=True)
            m["done"]+=1
            dump(a.out/"manifest.json",m)
    report=summarize(rows,arms)
    catalog=load(a.root)
    if choice:
        if batch=="closure49":
            from .lattice_close import tasks as choice_tasks
        elif batch=="field48":
            from .lattice_field import tasks as choice_tasks
        elif batch=="lattice47":
            from .lattice_panel import tasks as choice_tasks
        elif batch=="proof46":
            from .choice_proof import tasks as choice_tasks
        elif batch=="fresh45":
            from .choice_fresh import tasks as choice_tasks
        elif batch=="extra44":
            from .choice_extra import tasks as choice_tasks
        else:
            from .choice_panel import tasks as choice_tasks
        catalog["retail/"+batch]=choice_tasks(a.root)
    if linked and batch=="pre41":
        from .pre_panel import tasks as pre_tasks
        catalog["retail/pre41"] = pre_tasks(a.root)
    if linked and batch=="rev41":
        from .pre_revision import tasks as rev_tasks
        catalog["retail/rev41"] = rev_tasks(a.root)
    if linked and batch=="pre42":
        from .pre_next import tasks as new_tasks
        catalog["retail/pre42"] = new_tasks(a.root)
    if linked and batch=="pre43":
        from .pre_final import tasks as final_tasks
        catalog["retail/pre43"] = final_tasks(a.root)
    for arm in arms:
        stats=Counter()
        for row in rows:
            task=catalog[row["domain"]+"/"+row["split"]][row["index"]]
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
            stats["multi"]+=int(len(ref)>1)
            stats["multi_ok"]+=int(len(ref)>1 and e["y"])
            contacts=Counter(a["kwargs"]["content"] for t,a in h if t=="agent" and a["name"]=="respond"
                             and ("?" in a["kwargs"]["content"] or "authorize" in a["kwargs"]["content"]))
            stats["repeated"]+=int(any(c>1 for c in contacts.values()))
            stats["shared"]+=sum(c["shared"] for c in e["calls"])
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
