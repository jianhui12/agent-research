"""Append-only experiment folders. Carry forward actually paid developer responses only."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import monotonic
import traceback

from dav.goal_tasks import BATCH,task,order,Pay,initialize
from dav.goal_engine import run
from dav.goal_eval import score,summarize
from dav.ollama_worker import worker,MODEL


def load(folder):
    d=Path(folder)
    m=json.loads((d/"manifest.json").read_text())
    raw=(d/"panel.jsonl").read_bytes()
    assert sha256(raw).hexdigest()==m["sha256"]
    assert m["status"]=="complete" and m["kind"]=="dev"
    assert not (d/"errors.jsonl").stat().st_size
    rows=list(map(json.loads,raw.splitlines()))
    assert len(rows)==m["total"]==m["completed"]==json.load(open(d/"summary.json"))["n"]
    return m,{r["t"]["case"]:r for r in rows}


def execute(t,old,names,variants,fetch,live):
    cache={}
    online={}
    raw={}
    active=[]
    if old:
        assert old["t"]==t
        cache=old["cache"]
        init=old["init"]
    else:
        init_pay=Pay(t,fetch,{},True)
        init=initialize(t,init_pay)
        init["raw"]=init_pay.paid
        active.append(init_pay)
    arms={}
    sequence=[]
    if live:
        selected=variants[0]
        sequence=order(t["episode"],[selected,"v141","all"+selected[1:]])
        for k in sequence:
            pay=Pay(t,fetch,{},True)
            arms[k]=run(t,init,k,pay)
            raw[k]=pay.paid
            active.append(pay)
        for k in ("all"+selected[1:],"v141",selected):
            for h,z in raw[k].items():
                cache.setdefault(h,z)
    for k in names:
        if k not in arms:
            if k=="symbolic":
                pay=Pay(t,fetch,{},True)
            else:
                pay=Pay(t,fetch,cache,False)
            arms[k]=run(t,init,k,pay)
            active.append(pay)
    ref,bad=score(t,init["old"],arms)
    if "symbolic" in arms:
        assert arms["symbolic"]["success"] and not arms["symbolic"]["calls"]
    return dict(t=t,init=init,cache=cache,raw=raw,order=sequence,truth=ref,old_bad=bad,arms=arms,
        new_calls=sum(p.fresh for p in active),new_tools=sum(p.used_tools for p in active))


class Dry:
    def infer(self,text,verify,seed):
        return dict(value=1,seconds=0.001,input=1,output=1,model_s=0.,invalid=0,raw="1")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--kind",choices=["dev","check","smoke","livecheck","hold"],required=True)
    p.add_argument("--variants",nargs="+",required=True)
    p.add_argument("--base",required=True)
    p.add_argument("--parts",nargs="+",default=[])
    p.add_argument("--previous")
    p.add_argument("--freeze",type=Path)
    for k in ("volume","image","digest"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--gpu",type=int,required=True)
    a=p.parse_args()
    variants=a.variants
    target=variants[0]
    live=a.kind in ("livecheck","hold")
    if live:
        freeze=json.loads(a.freeze.read_text())
        assert freeze["variants"]==variants and a.base=="v141" and freeze["seed"]==14291
    else:
        freeze=None
    parts=a.parts if a.kind=="dev" else ["smoke" if a.kind=="check" else a.kind]
    if a.kind=="dev":
        assert parts and parts==["d1","d2","d3"][:len(parts)]
    names=list(dict.fromkeys(["v141",a.base]+variants+["all"+k[1:] for k in variants]+["symbolic"]))
    parent=None;prior={}
    if a.previous:
        parent,prior=load(a.previous)
        assert a.kind=="dev" and parent["digest"]==a.digest and parent["image"]==a.image
    tasks=[task(k,i) for k in parts for i in range(BATCH[k][1])]
    assert set(prior)<=set(t["case"] for t in tasks)
    d=a.out
    d.mkdir(exist_ok=False)
    started=monotonic()
    m=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pid=os.getpid(),kind=a.kind,model=MODEL,target=target,base=a.base,freeze=freeze,
        parts=parts,seed=[BATCH[k][0] for k in parts],bootstrap=14231,variants=variants,arms=names,
        previous=a.previous,parent=parent["sha256"] if parent else None,
        image=a.image,digest=a.digest,gpu=a.gpu,total=len(tasks),completed=0,status="running",
        budgets=sorted({tuple(t["budgets"]) for t in tasks}),records=0,requests=0,tools=0)
    def save():
        m["elapsed_s"]=monotonic()-started
        tmp=d/"progress.tmp"
        tmp.write_text(json.dumps(m,indent=2,allow_nan=False))
        tmp.replace(d/"manifest.json")
    save()
    rows=[]
    with (d/"errors.jsonl").open("x") as err,(d/"panel.jsonl").open("x") as log:
        try:
            with ExitStack() as stack:
                workers=[]
                def fetch():
                    if not workers:
                        workers.append(Dry() if a.kind=="check" else stack.enter_context(worker(a,m)))
                        save()
                    return workers[0]
                for t in tasks:
                    r=execute(t,prior.get(t["case"]),names,variants,fetch,live)
                    print(json.dumps(r,allow_nan=False,separators=(",",":")),file=log,flush=True)
                    rows.append(r)
                    m["requests"]+=r["new_calls"]
                    m["tools"]+=r["new_tools"]
                    m["completed"]+=1
                    m["records"]+=len(names)
                    save()
                    print("ROW",m["completed"],m["requests"],round(m["elapsed_s"],2),flush=True)
            s=summarize(rows,names,target,a.base,variants)
            (d/"summary.json").write_text(json.dumps(s,allow_nan=False))
            m.update(status="complete",sha256=sha256((d/"panel.jsonl").read_bytes()).hexdigest())
            print("DONE",len(rows),m["records"],flush=True)
        except BaseException:
            print(json.dumps(dict(trace=traceback.format_exc())),file=err)
            m["status"]="failed"
            raise
        finally:
            save()


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    main()
