"""Supplement a locked pilot with missing answers only, one GPU worker."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from dav.commit_bank import pack
from dav.ollama_worker import MODEL, worker


def collect(a, data, count, seed, source, mode, callback, info=None):
    directory = Path(a.prefix)
    directory.mkdir(exist_ok=False)
    start = time.monotonic()
    m = dict(model=MODEL, seed=seed, source=source, mode=mode, total=count, completed=0,
             image=a.image, gpu=a.gpu, status="running", pid=os.getpid(), requests=0,
             commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
             started=time.time(), budgets=[5,10], info=info)
    def save():
        m["elapsed_s"]=time.monotonic()-start
        tmp=directory/"progress.tmp"
        tmp.write_text(json.dumps(m,indent=2,allow_nan=False))
        tmp.replace(directory/"manifest.json")
    save()
    with (directory/"errors.jsonl").open("x") as errors,(directory/"panel.jsonl").open("x") as log:
        try:
            with worker(a,m) as w:
                save()
                print("LOADED",m["gpu_bytes"],m["startup_s"],flush=True)
                for ep,item in enumerate(data):
                    r=callback(item,w)
                    assert r["case"]==seed*1000+ep and r["episode"]==ep
                    print(json.dumps(r,separators=(",",":"),allow_nan=False),file=log,flush=True)
                    m["completed"]+=1
                    m["requests"]+=r["additional"]+r.get("online_new",0)
                    save()
                    print("ROW",ep+1,m["requests"],round(m["elapsed_s"],2),flush=True)
            assert m["completed"]==count
            m.update(finished=time.time(),status="complete",
                     sha256=sha256((directory/"panel.jsonl").read_bytes()).hexdigest())
            (directory/"summary.json").write_text(json.dumps(dict(n=count,requests=m["requests"],sha256=m["sha256"])))
            print("DONE",count,m["requests"],flush=True)
        except BaseException:
            m.update(status="failed")
            print(json.dumps(dict(trace=traceback.format_exc())),file=errors)
            raise
        finally:
            save()


def parser():
    p=argparse.ArgumentParser()
    p.add_argument("prefix")
    for k in ("volume","image","digest"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--gpu",type=int,required=True)
    return p


def main():
    p=parser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--expected",required=True)
    a=p.parse_args()
    m=json.loads((a.source/"manifest.json").read_text())
    old=(a.source/"episodes.jsonl").read_bytes()
    assert sha256(old).hexdigest()==a.expected and m["revision"]=="0.10.1"
    assert not (a.source/"errors.jsonl").stat().st_size and m["status"]=="complete"
    assert m["digest"]==a.digest and m["image"]==a.image and m["gpu"]==a.gpu
    assert (m["seed"],m["completed"]) in ((19101,2),(10161,48))
    collect(a,map(json.loads,old.splitlines()),m["completed"],m["seed"],a.expected,m["kind"],pack,
            dict(parent=m["commit"],config=m["config"]))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    main()
