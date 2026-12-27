"""CPU-only matched rolling benchmark. Each run uses new output prefixes."""
import argparse,csv,json,os,sys,subprocess,traceback
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from time import perf_counter
import numpy as np
from dav.benchmark import iter_episode_tasks,_commit_delta
from dav.benchmark_runtime import _source_digest
from dav.budget_sim import Watch
from dav.incremental import Incremental
from dav.pair_moments import Rolling
from dav.scenarios import ScenarioConfig,make_scenario
from dav.screening_sim import Oracle
from dav.simulator import SyntheticSimulator


def spec(n):
    return import_module("dav.pair_v09"+str(n))


def episode(arg):
    n,t,*variation=arg
    _,sc,top,ep,seed,planner,graph,_,rollouts,samples,_=t
    s,c=make_scenario(top,sc,graph_seed=graph)
    if variation:
        from dataclasses import replace
        weights=variation[0][ep%len(variation[0])]
        assert len(c.targets)==len(weights) and sum(t.error_loss for t in c.targets)==sum(weights)
        c=replace(c,targets=tuple(replace(t,error_loss=w) for t,w in zip(c.targets,weights)))
    mod=spec(n)
    arms=mod.ARMS
    names=list(arms)
    limit=32*len(s.graph.logical_nodes)
    start=ep%len(names)
    sim=SyntheticSimulator(c,initial_posterior_samples=samples)
    runs={}
    for u in names[start:]+names[:start]:
        fn=arms[u]
        p=Watch(Incremental(c,limit=limit,seed=planner),False) if fn is None else (
            mod.make(u,c,limit) if hasattr(mod,"make") else Rolling(c,limit,fn))
        begin=perf_counter()
        if hasattr(p,"bind_planner_seed"):
            p.bind_planner_seed(planner)
        result=sim.run(s,p,seed=seed)
        runs[u]=(result,p,perf_counter()-begin)
    answers={}
    refs={}
    for u in names:
        r,p,elapsed=runs[u]
        if r.initial_truth!=runs[names[0]][0].initial_truth or r.stop_decision is None:
            raise ArithmeticError("unpaired or truncated")
        path=tuple((x.decision.action_kind,x.decision.version_id) for x in r.steps)
        if path not in refs:
            z=Oracle(c,r.final_state).result
            refs[path]=z.baseline_cost-z.expected_total
        missed=int(refs[path]>1e-8)
        o=r.objective
        events=[x.recovery for x in r.steps if x.recovery]
        roll=[e for e in events if e.transaction_status=="rolled_back"]
        if arms[u] is None:
            tr=[dict(spent=t["spent"],plan=[d.action_kind,d.version_id]) for _,d,t,_ in p.history]
            spent=limit-p.policy.remaining
        else:
            tr=p.log
            spent=p.used
        if spent!=sum(t["spent"] for t in tr) or spent>limit or len(tr)!=len(path)+1:
            raise ArithmeticError("bad meter")
        def total(k):
            return sum(x.get(k,0) for x in tr)
        a=dict(j=o.total,error=o.error_loss,blocked=o.blocked_loss,verify=o.verification_cost,
            recover=o.recovery_cost,failed=int(not r.success),seconds=elapsed,spent=spent,
            harm=sum((_commit_delta(e,r,c) or 0)>0 for e in events),rollbacks=len(roll),
            wide_cost=sum(e.recovery_spent for e in roll if len(e.affected)>=2),
            missed=missed,late=int(missed and len(path)>=2),early=int(missed and len(path)<2),
            width=max(x.get("width",0) for x in tr),decisions=len(tr),pairs=total("pairs"),
            avail=total("available"),flip=sum("v1" in x and x["v1"]!=x["plan"] for x in tr),
            rescue=sum("v1" in x and x["v1"][0]=="stop" and x["plan"][0]!="stop" for x in tr),
            gain=sum(x["gain"]-x["one"] for x in tr if "one" in x),
            initial=tr[0].get("gain",0.)-tr[0].get("one",0.),trace=tr)
        for k in getattr(mod,"EXTRA",()):
            a[k]=total(k)
        if abs(a["j"]-a["error"]-a["blocked"]-.25*(a["verify"]+a["recover"]))>1e-8:
            raise ArithmeticError("objective")
        if hasattr(mod,"suffix_stats") and u!="fast":
            # Evaluation-only reconstruction, after the episode is over.
            changes=[_commit_delta(e,r,c) or 0. for e in events]
            a.update(mod.suffix_stats(a,changes,events))
        answers[u]=a
    rec=dict(topology=top,episode=ep,environment_seed=seed,graph_seed=graph,
             planner_seed=planner,first=names[start],limit=limit,arms=answers)
    if variation:
        rec.update(weights=weights)
    if hasattr(mod,"audit"):
        mod.audit(rec)
    return rec


def process(n,root,seed,num,workers,smoke,variation=None):
    source="results/cross_v0914_dev"+str(61 if smoke else seed)+".manifest.json"
    ref=json.load(open(source))
    assert ref["source_sha256"]=="077f856d2cdcc1b2b23f554b4b7160deb5b15b546a8ecbaf0c82c229667a8985"
    assert ref["status"]=="complete" and ref["topologies"]==["fanout","random_dag"]
    assert list(ref["scenarios"])==["derived_v5_r10_txn"]
    assert (ref["rollouts"],ref["posterior_samples"])==(64,5000)
    def path(k):
        return Path(root+"."+k)
    if list(Path(root).parent.glob(Path(root).name+".*")):
        raise FileExistsError(root)
    modes=list(spec(n).ARMS)
    args=dict(topologies=ref["topologies"],episodes=num,seed=seed,rollouts=64,posterior_samples=5000)
    tasks=list(iter_episode_tasks(**args,policies=["risk_joint_zero"],trace=True,
                 scenarios={k:ScenarioConfig(**v) for k,v in ref["scenarios"].items()}))
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    m=dict(**args,revision=n,commit=head,pid=os.getpid(),source_sha256=_source_digest(),workers=workers,
           input_manifest=source,policies=modes,scenarios=ref["scenarios"],rate=32,status="running",
           total_groups=len(tasks),completed_groups=0,failed_this_run=0,record_count=0)
    if variation:
        m["target_weight_cycle"]=variation
    def save():
        path("manifest.json").write_text(json.dumps(m,indent=2))
    save()
    rows=[]
    with path("errors.jsonl").open("x") as error,path("jsonl").open("x") as out:
        try:
            with ProcessPoolExecutor(workers) as pool:
                for t,r in zip(tasks,pool.map(episode,[(n,t,variation) if variation else (n,t) for t in tasks])):
                    assert (r["topology"],r["episode"])==t[2:4]
                    assert (r["environment_seed"],r["planner_seed"],r["graph_seed"])==t[4:7]
                    print(json.dumps(r,allow_nan=False,separators=(",",":")),file=out,flush=True)
                    rows.append(r)
                    m.update(completed_groups=len(rows),record_count=len(rows)*len(modes))
                    if len(rows)%60==0:
                        print(seed,len(rows),len(tasks),flush=True)
                        save()
            with path("summary.csv").open("x",newline="") as f:
                w=csv.writer(f)
                w.writerow(["topology","policy","n","mean_j","failures","p95","spent","late","harm","wide_cost","pairs"])
                for top in args["topologies"]:
                    for u in modes:
                        a=[r["arms"][u] for r in rows if r["topology"]==top]
                        assert len(a)==num
                        w.writerow([top,u,num,np.mean([x["j"] for x in a]),sum(x["failed"] for x in a),
                            np.quantile([x["seconds"] for x in a],.95),
                            *[sum(x[k] for x in a) for k in ("spent","late","harm","wide_cost","pairs")]])
            assert len(rows)==len(tasks)==2*num and len(list(csv.DictReader(path("summary.csv").open())))==len(modes)*2
            assert len({(r["episode"],r["topology"]) for r in rows})==len(rows)
            assert head==subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip() and _source_digest()==m["source_sha256"]
            m.update(status="complete")
        except BaseException:
            m.update(status="failed",failed_this_run=1)
            print(json.dumps(dict(error=traceback.format_exc())),file=error)
            raise
        finally:
            save()
    assert path("errors.jsonl").stat().st_size==0
    print("SMOKE_OK" if smoke else "DONE",seed,len(rows),m["record_count"],m["source_sha256"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("revision",type=int)
    parser.add_argument("prefix")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--also-heterogeneous",action="store_true")
    x=parser.parse_args()
    if x.smoke:
        process(x.revision,x.prefix,1058+x.revision,2,2,True)
    else:
        for seed,num in ((61,120),(62,240)):
            process(x.revision,x.prefix+str(seed),seed,num,32,False)
    if x.also_heterogeneous:
        from itertools import permutations
        assert x.revision in (36,37)
        cycle=tuple(permutations((5,15,40)))
        if x.smoke:
            process(x.revision,x.prefix+"_weighted",1058+x.revision,2,2,True,cycle)
        else:
            for seed,num in ((61,120),(62,240)):
                process(x.revision,x.prefix+"_weighted"+str(seed),seed,num,32,False,cycle)
