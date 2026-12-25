"""Replay visible histories only. No simulator rollouts or latent labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np

from dav.benchmark_runtime import _source_digest
from dav.joint_actions import recover_successors
from dav.prefix_inspection import plan
from dav.scenarios import ScenarioConfig, make_scenario

MODES = ("direct","before","full","ends","source","birth","free","decorrelated")


def replay(state, action):
    """只按已记载的操作结果选择分支，不按后续观测或真值选分支。"""
    r = action["recovery"]
    signature = [(e["action"], e["version_id"], e["outcome"]) for e in r["events"]]
    for _, child, outcome, _ in recover_successors(state, action["version_id"]):
        if [(e.action, e.version_id, e.outcome) for e in outcome.events] == signature:
            assert outcome.transaction_status == r["transaction_status"]
            if outcome.transaction_status == "committed":
                assert outcome.replacements == r["replacements"]
            return child
    raise AssertionError("找不到匹配的事务分支")


def worker(arg):
    tr, sc = arg
    s, c = make_scenario(tr["topology"], sc, graph_seed=tr["graph_seed"])
    n = 0
    for x in tr["steps"]:
        if s.budgets.verification_remaining == 1:
            break
        if x["recovery"]:
            s = replay(s,x)
        else:
            s.record_verification(x["version_id"],x["observation"])
        n += 1
    answer = dict(topology=tr["topology"], episode=tr["episode"],
                  environment_seed=tr["environment_seed"], planner_seed=tr["planner_seed"],
                  graph_seed=tr["graph_seed"], history=n)
    if s.budgets.verification_remaining != 1:
        return dict(answer, eligible=False, diff={a:0. for a in MODES})
    start = time.perf_counter()
    result = plan(s,c)
    elapsed = time.perf_counter()-start
    plans = result["plans"]
    diff = {a: plans["ends"]["gain"]-plans[a]["gain"] for a in MODES}
    return dict(answer, eligible=True, diff=diff, seconds=elapsed, **result)


def load_histories(prefix, smoke):
    m = json.loads(Path(prefix+".manifest.json").read_text())
    assert m["seed"]==61 and m["status"]=="complete" and m["completed_groups"]==240
    assert not m["failed_this_run"] and Path(prefix+".errors.jsonl").stat().st_size==0
    assert m["source_sha256"]=="077f856d2cdcc1b2b23f554b4b7160deb5b15b546a8ecbaf0c82c229667a8985"
    assert m["topologies"]==["fanout","random_dag"] and m["episodes"]==120
    sc = ScenarioConfig(**m["scenarios"]["derived_v5_r10_txn"])
    entries = []
    with open(prefix+".trace.jsonl") as f:
        for line in f:
            t=json.loads(line)
            if t["policy"]!="risk_joint_zero" or (smoke and t["episode"]!=0):
                continue
            assert t["scenario_id"]=="derived_v5_r10_txn"
            # Only observable operation history is passed to the estimator.
            r={k:t[k] for k in ("topology","episode","environment_seed","graph_seed","planner_seed")}
            r["steps"]=[]
            for x in t["steps"]:
                op=x["recovery"]
                item=None if not op else {k:op[k] for k in ("events","transaction_status","replacements")}
                r["steps"].append(dict(version_id=x["version_id"], observation=x["observation"], recovery=item))
            entries.append((r,sc))
    entries.sort(key=lambda z:(z[0]["episode"],z[0]["topology"]))
    size=2 if smoke else 240
    assert len(entries)==len({(x["topology"],x["episode"]) for x,_ in entries})==size
    assert set(Counter(x["environment_seed"] for x,_ in entries).values())=={2}
    return m, entries


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    m, work=load_histories(args.input,args.smoke)
    def output(ext):
        return Path(args.output+"."+ext)
    if any(output(z).exists() for z in ("manifest.json","jsonl","errors.jsonl","summary.csv")):
        raise FileExistsError(args.output)
    info=dict(status="running",seed=m["seed"],scenario=m["scenarios"],
              commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              source_sha256=_source_digest(),input_digest=m["source_sha256"],
              config=vars(args),total=len(work),completed=0)
    manifest=output("manifest.json")
    with manifest.open("x") as f:
        json.dump(info,f,indent=2)
    rows=[]
    with output("errors.jsonl").open("x") as err,output("jsonl").open("x") as out:
        try:
            with ProcessPoolExecutor(args.workers) as ex:
                for row in ex.map(worker,work):
                    print(json.dumps(row,allow_nan=False),file=out,flush=True)
                    rows.append(row)
                    if len(rows)%40==0:
                        print("progress",len(rows),len(work),flush=True)
            with output("summary.csv").open("x",newline="") as f:
                writer=csv.writer(f)
                writer.writerow(("policy","total","eligible","mean_delta_vs_ends","wins","ties","losses"))
                for a in MODES:
                    z=np.array([r["diff"][a] for r in rows])
                    writer.writerow((a,len(rows),sum(r["eligible"] for r in rows),float(z.mean()),
                                     int((z < -1e-8).sum()),int((abs(z)<=1e-8).sum()),int((z>1e-8).sum())))
            info["status"]="complete"
        except BaseException:
            info["status"]="failed"
            print(json.dumps(dict(error=traceback.format_exc())),file=err)
            raise
        finally:
            info["completed"]=len(rows)
            manifest.write_text(json.dumps(info,indent=2))
    print(info["status"], len(rows),info["source_sha256"])


if __name__ == "__main__":
    main()
