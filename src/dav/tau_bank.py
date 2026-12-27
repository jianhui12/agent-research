"""Collect a blind response table. Scoring never appears in the agent input."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from time import perf_counter
import json
import os
import subprocess as sp

from .tau_tasks import PIN, Sandbox, split_inputs, seed, prepare, actions, reference, grade
from .tau_worker import Q, G, worker, infer


def key(v):
    return ",".join(map(str,v))


def dump(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(p)


def revision():
    return sp.check_output(["git","rev-parse","HEAD"],text=True).strip()


def options():
    p=ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--image")
    p.add_argument("--volume")
    p.add_argument("--gpu",type=int)
    return p


def public(slots):
    return [dict(name=s["name"],kind=s["kind"],op=s["op"],n=s["n"],
                 size=len(s["prompt"])) for s in slots]


def draw(w,slots,tid,role,i,model):
    return infer(w,model,slots[i],seed(15219,tid,i,role),role!="draft")


def base(slots,tid,group,domain,phase,plan,draft):
    return dict(id=tid,group=group,domain=domain,phase=phase,x=public(slots),
                k=min(2,len(plan)),draft=draft,v=[z["value"] or 0 for z in draft])


def alternatives(v,reviews,k):
    yield v
    pairs={(i,z["value"]) for rs in reviews.values() for i,z in enumerate(rs)
           if z["value"] is not None and v[i]!=z["value"]}
    for n in range(1,k+1):
        for subset in combinations(sorted(pairs),n):
            if len(dict(subset))!=n:
                continue
            a=list(v)
            for i,val in subset:
                a[i]=val
            yield a


def collect(box,w,d,group,r,phase,dry):
    tid=d+"-"+str(r["task_id"])
    slots,plan=prepare(d,r["task_id"],r["traj"])
    def ask(role,model):
        return [dict(value=1,cost=0.) if dry else draw(w,slots,tid,role,i,model)
                for i in range(len(slots))]
    row=base(slots,tid,group,d,phase,plan,ask("draft",Q))
    rs=row["reviews"]={role:ask(role,model) for role,model in [("other",G),("same",Q)]}
    oracle=reference(box,d,r)
    def run(v):
        return grade(box.execute(d,actions(plan,v)),oracle)
    row["archive"]=run(None)
    row["ref_errors"]=oracle[2]
    row["mismatch"]=int(row["archive"]["y"]!=r["reward"])
    row["scores"]={key(v):run(v) for v in alternatives(row["v"],rs,row["k"])}
    return row


def main():
    p=options()
    p.add_argument("--part",choices=["smoke","dev","dry"],required=True)
    a=p.parse_args()
    bins=split_inputs(a.root)
    groups=[{g for d,g,r in b} for b in bins.values()]
    assert sum(map(len,groups))==len(set.union(*groups))
    print({p:len(b) for p,b in bins.items()},flush=True)
    box=Sandbox(a.root)
    if a.part=="dry":
        for d,g,r in bins["smoke"]:
            print(collect(box,None,d,g,r,"dry",True)["mismatch"])
        return
    a.out.mkdir()
    todo=[(d,g,r,p) for p in (["smoke"] if a.part=="smoke" else ["cal","d1","d2","d3"])
          for d,g,r in bins[p]]
    start=perf_counter()
    m=dict(commit=revision(),pid=os.getpid(),source=PIN,seed=15219,part=a.part,
           image=a.image,gpu=a.gpu,total=len(todo),done=0)
    dump(a.out/"manifest.json",m)
    invalid=bad=errors=corrupt=calls=0
    with worker(a,m) as w, (a.out/"bank.jsonl").open("x") as f:
        for d,g,r,phase in todo:
            row=collect(box,w,d,g,r,phase,False)
            bad+=row["mismatch"]
            errors+=len(row["ref_errors"])
            for rr in [row["draft"],*row["reviews"].values()]:
                invalid+=sum(z["value"] is None for z in rr)
                calls+=len(rr)
                corrupt+=sum(z["tokens"]>=2048 for z in rr)
            print(json.dumps(row),file=f,flush=True)
            m["done"]+=1
            dump(a.out/"manifest.json",m)
            print(phase,m["done"],round(perf_counter()-start,2),calls,invalid,bad)
    m["wall"]=perf_counter()-start
    dump(a.out/"manifest.json",m)
    dump(a.out/"summary.json",dict(done=m["done"],calls=calls,invalid=invalid,
         archive_mismatch=bad,ref_errors=errors,context_limit=corrupt,wall=m["wall"]))


if __name__=="__main__":
    main()
