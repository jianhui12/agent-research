"""Evaluate frozen policies without access to a model worker."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from dav.source_eval import load, evaluate, metrics, compare, bootstrap


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("bank")
    p.add_argument("--more")
    p.add_argument("--target",required=True)
    p.add_argument("--base",required=True)
    p.add_argument("--other",nargs="*",default=[])
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    src,rows=load(a.bank)
    batches=[src]
    assert a.smoke==(src["mode"]=="smoke")
    assert src["mode"] in ("dev","smoke","hold")
    if a.more:
        b,extra=load(a.more)
        assert (src["mode"],b["mode"])==("dev","extra")
        assert b["digest"]==src["digest"] and b["image"]==src["image"]
        batches.append(b)
        rows.extend(extra)
    if src["mode"]=="hold":
        f=src["info"]["freeze"]
        assert a.target==f["selected"] and a.base=="v103" and a.other==f["others"]
    names=list(dict.fromkeys(["none","v103","root","root7","near","random",a.base,a.target]+a.other))
    d=a.out
    d.mkdir(exist_ok=False)
    start=time.monotonic()
    m=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
           pid=os.getpid(),base=a.base,target=a.target,seed=[b["seed"] for b in batches],
           batches=[b["sha256"] for b in batches],budgets=[5,10],bootstrap=11231,
           arms=names+["shadow"],total=len(rows),completed=0,status="running",
           records=0,digest=src["digest"])
    def save():
        m["elapsed_s"]=time.monotonic()-start
        (d/"manifest.tmp").write_text(json.dumps(m,indent=2))
        (d/"manifest.tmp").replace(d/"manifest.json")
    save()
    with (d/"errors.jsonl").open("x") as err:
        try:
            decisions=[]
            with (d/"decisions.jsonl").open("x") as log:
                for r in rows:
                    record=evaluate(r,names,a.target)
                    print(json.dumps(record,allow_nan=False),file=log,flush=True)
                    decisions.append(record)
                    m["completed"]+=1
                    m["records"]+=len(m["arms"])
                    save()
            ix=bootstrap(decisions)
            arms={k:[r["arms"][k] for r in decisions] for k in m["arms"]}
            summary=dict(n=len(rows),eligible=sum(r["eligible"] for r in decisions),
                arms={k:metrics(v) for k,v in arms.items()},
                paired={k:compare(arms[a.target],v,ix) for k,v in arms.items() if k!=a.target or k==a.base},
                vs103={k:compare(v,arms["v103"],ix) for k,v in arms.items()})
            (d/"summary.json").write_text(json.dumps(summary,allow_nan=False))
            m.update(status="complete",sha256=sha256((d/"decisions.jsonl").read_bytes()).hexdigest())
            print("DONE",len(rows),m["records"])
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
