"""One process and one worker. No network API. Refuse duplicate prefixes."""
import argparse
from hashlib import sha256
import json
import os
import subprocess
import time
import traceback
from pathlib import Path
from statistics import mean
from dataclasses import asdict

import numpy as np
from dav.ollama_worker import MODEL,worker
from dav.real_pilot import CFG
from dav.evidence_pilot import ARMS,SEEDS,SIZES,choose,episode


def calibration(directory,commit,digest,image):
    base=Path(directory)
    m=json.loads((base/"manifest.json").read_text())
    data=(base/"episodes.jsonl").read_bytes()
    assert m["kind"]=="cal" and m["commit"]==commit and m["status"]=="complete"
    assert m["digest"]==digest and m["image"]==image and m["seed"]==SEEDS["cal"]
    assert m["completed"]==SIZES["cal"] and m["requests"]==112 and m["config"]==asdict(CFG)
    assert not (base/"errors.jsonl").stat().st_size
    chosen,score=choose([json.loads(line) for line in data.splitlines()])
    assert json.loads((base/"summary.json").read_text())==dict(chosen=chosen,score=score)
    return chosen,sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("prefix")
    for k in ("volume","digest","image"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--kind",choices=SEEDS,required=True)
    p.add_argument("--calibration")
    a=p.parse_args()
    root=Path(a.prefix)
    if not __debug__:
        raise RuntimeError("assertions required")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    chosen,cal_hash=(calibration(a.calibration,commit,a.digest,a.image) if a.kind=="dev" else ([],None))
    root.mkdir(exist_ok=False)
    start=time.monotonic()
    seed,n=SEEDS[a.kind],SIZES[a.kind]
    names=ARMS if a.kind!="cal" else ()
    meta=dict(revision="0.10.1",kind=a.kind,cal_sha256=cal_hash,chosen=chosen,commit=commit,pid=os.getpid(),model=MODEL,seed=seed,
              total=n,completed=0,config=asdict(CFG),arms=names,gpu=a.gpu,
              image=a.image,status="running",started=time.time())
    def save():
        tmp=root/"progress.tmp"
        tmp.write_text(json.dumps(meta,indent=2,allow_nan=False))
        tmp.replace(root/"manifest.json")
    save()
    done=[]
    with (root/"errors.jsonl").open("x") as err,(root/"episodes.jsonl").open("x") as out:
        try:
            with worker(a,meta) as backend:
                save()
                print("LOADED",meta["digest"],meta["gpu_bytes"],meta["startup_s"],flush=True)
                for j in range(n):
                    r=episode(a.kind,j,backend,chosen)
                    print(json.dumps(r,allow_nan=False,separators=(",",":")),file=out,flush=True)
                    done.append(r)
                    meta.update(completed=j+1,elapsed_s=time.monotonic()-start)
                    save()
                    print("ROW",j+1,len(r["calls"]),round(r["seconds"],3),round(meta["elapsed_s"],2),flush=True)
            summary={}
            if a.kind=="cal":
                picks,score=choose(done)
                summary=dict(chosen=picks,score=score)
            for u in names:
                arms=[r["arms"][u] for r in done]
                summary[u]=dict(n=n,success=sum(1-x["failed"] for x in arms),
                    mean_j=mean(x["j"] for x in arms),
                    mean_verify=mean(x["verify"] for x in arms),
                    mean_recover=mean(x["recover"] for x in arms),
                    p95_planning=float(np.quantile([x["planning_s"] for x in arms],.95)))
            (root/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
            meta.update(status="complete",records=n*max(1,len(names)),
                        requests=sum(len(r["calls"]) for r in done),
                        elapsed_s=time.monotonic()-start,finished=time.time())
            print("DONE",n,meta["records"],meta["requests"],meta["elapsed_s"],flush=True)
        except BaseException:
            meta.update(status="failed",elapsed_s=time.monotonic()-start)
            print(json.dumps(dict(completed=len(done),error=traceback.format_exc())),file=err)
            raise
        finally:
            save()


if __name__=="__main__":
    main()
