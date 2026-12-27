"""Counterbalanced, uncached review calls, atomic commit at a common cutoff."""
import json
import os
from time import perf_counter
from pathlib import Path
from random import Random

from .tau_tasks import Sandbox,split_inputs,prepare,actions,grade,reference,seed,PIN
from .tau_worker import worker,Q,G,P,M
from .tau_bank import options,base,draw,key,dump,revision
from .tau_replay import result,controls,load_bank
from .tau_policy import observe,Calibration,make_policy
from .tau_metric import stats

MODELS={"same":Q,"other":G}
SECOND={"same":P,"other":G,"qwen":Q,"mistral":M}


def live(box,w,cal,r,slots,plan,arm,initial):
    t=perf_counter()
    o=observe(r)
    pol=make_policy(cal,arm,o)
    deadline=o["k"]*cal.deadline
    history=[initial]
    v=r["v"]
    trace=[]
    late=0
    for _ in range(o["k"]):
        left=deadline-(perf_counter()-t)
        if left<=0:
            break
        request=pol.query(left)
        if request is None:
            break
        i,a=request
        role="same" if a=="qwen" else a
        z=draw(w,slots,o["id"],role,i,cal.providers[a])
        u=pol.commit(i,z["value"])
        state=history[-1]
        if u!=v and perf_counter()-t<=deadline:
            state=box.execute(r["domain"],actions(plan,u))
        elapsed=perf_counter()-t
        trace.append([i,a,z,u,elapsed])
        if elapsed>deadline:
            late=1
            break
        v=u
        history.append(state)
    return history,v,perf_counter()-t,trace,late


def episode(box,w,d,g,record,phase,cal,arms):
    tid=d+"-"+str(record["task_id"])
    t=perf_counter()
    slots,plan=prepare(d,record["task_id"],record["traj"])
    draft=[draw(w,slots,tid,"draft",i,cal.providers["same"]) for i in range(len(slots))]
    r=base(slots,tid,g,d,phase,plan,draft)
    from .tau_links import links,support,scope
    r["links"]=links(plan)
    r["support"]=support(plan,slots)
    r["scope"]=scope(plan)
    init=box.execute(d,actions(plan,r["v"]))
    setup=perf_counter()-t
    order=list(arms)
    Random(seed(15219,tid,"arms")).shuffle(order)
    pending={a:live(box,w,cal,r,slots,plan,a,init) for a in order}
    # Reward is not constructed until all arms have stopped.
    oracle=reference(box,d,record)
    r["archive"]=grade(box.execute(d,actions(plan)),oracle)
    r["scores"]={key(r["v"]):grade(init,oracle)}
    results=controls(r)
    results["draft"]["setup"]=setup
    for a,(history,v,s,trace,late) in pending.items():
        zs=[grade(state,oracle) for state in history]
        results[a]=result(zs[-1],v,r["v"],s,len(trace),late,[z["y"] for z in zs],trace)
    return dict(id=tid,group=g,domain=d,order=order,k=r["k"],draft=draft,arms=results,
                mismatch=int(r["archive"]["y"]!=record["reward"]),ref_errors=oracle[2])


def main():
    p=options()
    p.add_argument("--extra",type=Path)
    p.add_argument("--freeze",type=Path,required=True)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--phase",choices=["check","h1","h2"],required=True)
    a=p.parse_args()
    cfg=json.loads(a.freeze.read_text())
    assert a.phase in ["check",cfg["phase"]]
    records,h=load_bank(a.bank)
    assert cfg["bank_sha256"]==h
    cal=Calibration([r for r in records if r["phase"]=="cal"])
    assert bool(a.extra)==(cfg["phase"]=="h2")
    cal.providers=SECOND if a.extra else MODELS
    arms=cfg["arms"]
    assert len(arms)==len(set(arms))
    box=Sandbox(a.root)
    todo=split_inputs(a.root)[a.phase]
    assert not {g for d,g,r in todo}&{r["group"] for r in records}
    a.out.mkdir()
    start=perf_counter()
    m=dict(part=a.phase,commit=revision(),seed=15219,pid=os.getpid(),source=PIN,arms=arms,
           image=a.image,gpu=a.gpu,deadline=cal.deadline,bank=h,total=len(todo),done=0)
    dump(a.out/"manifest.json",m)
    rows=[]
    with worker(a,m) as w,(a.out/"panel.jsonl").open("x") as f:
        for d,g,r in todo:
            row=episode(box,w,d,g,r,a.phase,cal,arms)
            print(json.dumps(row),file=f,flush=True)
            rows.append(row)
            m["done"]+=1
            dump(a.out/"manifest.json",m)
            print(m["done"],round(perf_counter()-start,2))
    report=stats(rows,["draft","archive",*arms])
    report["mismatch"]=sum(r["mismatch"] for r in rows)
    report["ref_errors"]=sum(len(r["ref_errors"]) for r in rows)
    report["invalid"]=sum(z["value"] is None for r in rows for z in r["draft"]+
            [e[2] for a in arms for e in r["arms"][a]["events"]])
    m["wall"]=perf_counter()-start
    dump(a.out/"manifest.json",m)
    dump(a.out/"summary.json",report)


if __name__=="__main__":
    main()
