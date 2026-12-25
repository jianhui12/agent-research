"""Run synthetic ablations on matched rolling V1R1 policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import traceback
import numpy as np

from dav.benchmark import iter_episode_tasks
from dav.benchmark_runtime import _source_digest
from dav.transfer_sim import ARMS, RATES, episode
from dav.scenarios import ScenarioConfig


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("reference",help="frozen synthetic configuration manifest")
    ap.add_argument("output",help="new output prefix")
    ap.add_argument("--seed",required=True,type=int)
    ap.add_argument("--episodes",required=True,type=int)
    ap.add_argument("--workers",type=int,default=8)
    args=ap.parse_args()
    if min(args.episodes,args.workers)<1:
        raise ValueError("positive episodes and workers required")
    m=json.loads(Path(args.reference).read_text())
    assert m["source_sha256"]=="077f856d2cdcc1b2b23f554b4b7160deb5b15b546a8ecbaf0c82c229667a8985"
    config=m["scenarios"]
    assert list(config)==["derived_v5_r10_txn"] and m["status"]=="complete"
    assert m["topologies"]==["fanout","random_dag"]
    assert (m["rollouts"],m["posterior_samples"])==(64,5000)
    params=dict(episodes=args.episodes,seed=args.seed,topologies=m["topologies"],
                rollouts=m["rollouts"],posterior_samples=m["posterior_samples"])
    work=list(iter_episode_tasks(**params,policies=["risk_joint_zero"],
               scenarios={k:ScenarioConfig(**v) for k,v in config.items()},trace=True))
    def path(suffix):
        return Path(args.output+"."+suffix)
    if any(path(x).exists() for x in ("manifest.json","jsonl","summary.csv","errors.jsonl")):
        raise FileExistsError(args.output)
    info=dict(**params,status="running",rates=RATES,scenarios=config,policies=ARMS,workers=args.workers,
              total_groups=len(work),completed_groups=0,failed_this_run=0,record_count=0,
              source_sha256=_source_digest(),input_manifest=args.reference,
              commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    manifest=path("manifest.json")
    with manifest.open("x") as f:
        json.dump(info,f,indent=2)
    records=[]
    with path("errors.jsonl").open("x") as err,path("jsonl").open("x") as out:
        try:
            with ProcessPoolExecutor(args.workers) as ex:
                for r in ex.map(episode,work):
                    print(json.dumps(r,allow_nan=False),file=out,flush=True)
                    for item in r["arms"].values():
                        del item["trace"]  # already persisted, summaries need only aggregates
                    records.append(r)
                    if len(records)%40==0:
                        print("progress",len(records),len(work),flush=True)
            with path("summary.csv").open("x",newline="") as f:
                w=csv.writer(f)
                w.writerow(("topology","policy","n","decisions","mean_j","failures",
                            "harmful","wide_cost","p95","calls","spent","missed","late","forced","early","mean_local_sum","mean_bound_sum","partial","cuts","mean_credit","mean_initial_q","saved","complements","extensions","drift","max_tv"))
                for top in m["topologies"]:
                    rows=[r for r in records if r["topology"]==top]
                    for mode in ARMS:
                        z=[r["arms"][mode] for r in rows]
                        w.writerow((top,mode,len(z),sum(x["decisions"] for x in z),
                                    np.mean([x["j"] for x in z]),sum(x["failed"] for x in z),
                                    sum(x["harm"] for x in z),sum(x["wide_cost"] for x in z),
                                    np.quantile([x["seconds"] for x in z],.95),
                                    sum(x["calls"] for x in z),sum(x["spent"] for x in z),
                                    sum(x["missed"] for x in z),sum(x["late"] for x in z),
                                    sum(x["forced"] for x in z),
                                    np.mean([x["early"] for x in z]),
                                    np.mean([x["regret"] for x in z]),
                                    np.mean([x["certificate"] for x in z]),
                                    sum(x["partial"] for x in z),sum(x["cuts"] for x in z),
                                    np.mean([x["credit"] for x in z]),np.mean([x["initial_q"] for x in z]),
                                    sum(x["saved"] for x in z),sum(x["complements"] for x in z),
                                    sum(x.get("extends",0) for x in z),sum(x.get("drift",0) for x in z),
                                    max(x["tv"] for x in z)))
            info["status"]="complete"
        except BaseException:
            info.update(status="failed",failed_this_run=1)
            print(json.dumps(dict(error=traceback.format_exc())),file=err)
            raise
        finally:
            info.update(completed_groups=len(records),record_count=len(records)*len(ARMS))
            manifest.write_text(json.dumps(info,indent=2))
    print("DONE",info["completed_groups"],info["record_count"],info["source_sha256"])


if __name__ == "__main__":
    main()
