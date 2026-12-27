"""One locked CPU decision study on immutable model responses."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from dav.commit_eval import CONTROLS, load_panel, evaluate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("panel")
    p.add_argument("--train")
    p.add_argument("--base",required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--other",nargs="*",default=[])
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    start=time.monotonic()
    root=a.output
    root.mkdir(exist_ok=False)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    meta=dict(commit=commit,pid=os.getpid(),status="running",panel=a.panel,
              started=time.time(),smoke=a.smoke,completed=0,budgets=[5,10],target=a.target,base=a.base)
    def save():
        meta["elapsed_s"]=time.monotonic()-start
        tmp=root/"progress.tmp"
        tmp.write_text(json.dumps(meta,indent=2,allow_nan=False))
        tmp.replace(root/"manifest.json")
    save()
    with (root/"errors.jsonl").open("x") as err:
        try:
            m,rows=load_panel(a.panel)
            if a.train:
                t,training=load_panel(a.train)
                assert t["mode"]=="dev" and m["seed"]!=t["seed"]
                assert not ({r["case"] for r in rows} & {r["case"] for r in training})
                assert t["digest"]==m["digest"]
                meta["train_sha"]=t["sha256"]
            else:
                assert m["mode"] in ("dev","smoke")
                training=rows
            if a.smoke:
                rows=rows[:2]
            names=list(dict.fromkeys([*CONTROLS,a.base,*a.other,a.target]))
            meta.update(arms=names,total=len(rows),seed=m["seed"],digest=m["digest"],
                        source_sha=m["sha256"],model_commit=m["commit"])
            save()
            result,logs=evaluate(rows,training,names,a.base,a.target)
            with (root/"decisions.jsonl").open("x") as f:
                for r in logs:
                    print(json.dumps(r,allow_nan=False),file=f)
            (root/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
            meta.update(status="complete",records=len(rows)*len(names),completed=len(rows),
                        sha256=sha256((root/"decisions.jsonl").read_bytes()).hexdigest())
            print("DONE",len(rows),a.target,result["arms"][a.target],flush=True)
        except BaseException:
            print(json.dumps(dict(trace=traceback.format_exc())),file=err)
            meta.update(status="failed")
            raise
        finally:
            save()


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    main()
