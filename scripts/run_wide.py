"""Evaluate frozen policies without access to a model worker."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from dav.wide_eval import load,evaluate,bootstrap,summary as metrics,compare
from dav.wide_bank import task


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("bank",nargs="+")
    p.add_argument("--target",required=True)
    p.add_argument("--base",required=True)
    p.add_argument("--other",nargs="*",default=[])
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--supplement",type=Path)
    a=p.parse_args()
    batches=[]
    rows=[]
    for path in a.bank:
        b,part=load(path)
        batches.append(b)
        rows.extend((task(b["mode"],i),r) for i,r in enumerate(part))
    src=batches[0]
    modes=[b["mode"] for b in batches]
    assert all(b["digest"]==src["digest"] and b["image"]==src["image"] for b in batches)
    assert a.smoke==(modes==["smoke"])
    if src["mode"]=="hold":
        f=src["info"]["freeze"]
        assert a.target==f["selected"] and a.base=="all_"+a.target and not a.other and modes==["hold"]
    elif not a.smoke:
        assert modes==["d1","d2","d3"][:len(modes)]
    supplement=None
    if a.supplement:
        from dav.wide_engine import index
        d=a.supplement
        assert "hold" not in modes
        u=json.loads((d/"manifest.json").read_text())
        raw=(d/"panel.jsonl").read_bytes()
        assert u["status"]=="complete" and u["digest"]==src["digest"]
        assert not (d/"errors.jsonl").stat().st_size
        assert all(u["source"][b["mode"]]==b["sha256"] for b in batches)
        supplement=sha256(raw).hexdigest()
        assert supplement==u["sha256"]
        extra={r["case"]:r for r in map(json.loads,raw.splitlines())}
        assert len(extra)==u["completed"]==u["total"]
        for t,r in rows:
            r["table"].extend(extra[t["case"]]["table"])
            index(r["table"])
    variants=list(dict.fromkeys([a.target]+a.other))
    names=list(dict.fromkeys(["initial","leaf","legacy","full",a.base]+variants+
                ["all_"+k for k in variants]+["off_"+a.target]))
    d=a.out
    d.mkdir(exist_ok=False)
    start=time.monotonic()
    m=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
           pid=os.getpid(),base=a.base,target=a.target,seed=[b["seed"] for b in batches],
           batches=[b["sha256"] for b in batches],budgets=[b["budgets"] for b in batches],bootstrap=12231,
           arms=names,total=len(rows),completed=0,status="running",
           records=0,supplement=supplement,digest=src["digest"])
    def save():
        m["elapsed_s"]=time.monotonic()-start
        (d/"manifest.tmp").write_text(json.dumps(m,indent=2))
        (d/"manifest.tmp").replace(d/"manifest.json")
    save()
    with (d/"errors.jsonl").open("x") as err:
        try:
            decisions=[]
            with (d/"decisions.jsonl").open("x") as log:
                for t,r in rows:
                    record=evaluate(t,r,names)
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
                versus_full={k:compare(arms[k],arms["all_"+k],ix) for k in variants})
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
