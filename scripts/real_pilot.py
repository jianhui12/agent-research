"""One process and one worker. No network API. Refuse duplicate prefixes."""
import argparse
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
from dav.real_pilot import ARMS,CFG,episode


def main():
    p=argparse.ArgumentParser()
    p.add_argument("prefix")
    for k in ("volume","digest","image"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    root=Path(a.prefix)
    root.mkdir(exist_ok=False)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    start=time.monotonic()
    seed,n=(19001,2) if a.smoke else (10061,36)
    meta=dict(revision="0.10.0",commit=commit,pid=os.getpid(),model=MODEL,seed=seed,
              total=n,completed=0,config=asdict(CFG),arms=ARMS,gpu=a.gpu,
              image=a.image,smoke=a.smoke,status="running",started=time.time())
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
                    r=episode(seed,j,backend)
                    print(json.dumps(r,allow_nan=False,separators=(",",":")),file=out,flush=True)
                    done.append(r)
                    meta.update(completed=j+1,elapsed_s=time.monotonic()-start)
                    save()
                    print("ROW",j+1,len(r["calls"]),round(r["seconds"],3),round(meta["elapsed_s"],2),flush=True)
            summary={}
            for u in ARMS:
                arms=[r["arms"][u] for r in done]
                summary[u]=dict(n=n,success=sum(1-x["failed"] for x in arms),
                    mean_j=mean(x["j"] for x in arms),
                    mean_verify=mean(x["verify"] for x in arms),
                    mean_recover=mean(x["recover"] for x in arms),
                    p95_planning=float(np.quantile([x["planning_s"] for x in arms],.95)))
            (root/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
            meta.update(status="complete",records=n*len(ARMS),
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
