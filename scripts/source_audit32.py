"""Reconstruct observed prefixes only. Never read the simulated terminal outcome."""
import json,os,subprocess,sys,traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from dav.benchmark_runtime import _source_digest
from dav.scenarios import ScenarioConfig,make_scenario
from dav.simulator import SyntheticSimulator
from dav.source_audit32 import compare,snapshot


def histories():
    groups={}
    for seed in (61,62):
        stem="results/check_v0931_dev"+str(seed)
        m=json.load(open(stem+".manifest.json"))
        assert m["status"]=="complete" and not Path(stem+".errors.jsonl").stat().st_size
        cfg=ScenarioConfig(**next(iter(m["scenarios"].values())))
        for r in map(json.loads,open(stem+".jsonl")):
            a=r["arms"]["check"]["trace"]
            for i,(x,y) in enumerate(zip(a,r["arms"]["both"]["trace"])):
                if x["plan"]==y["plan"]:
                    continue
                if x["plan"][0]==y["plan"][0]=="recover":
                    assert all(t["plan"][0]=="verify" for t in a[:i])
                    top=r["topology"]
                    gs=r["graph_seed"] if top=="random_dag" else 0
                    s,c=make_scenario(top,cfg,graph_seed=gs)
                    seq=iter([t["plan"][1] for t in a[:i]])
                    def replay(state):
                        v=next(seq,None)
                        return SimpleNamespace(version_id=v,action_kind="verify" if v else "stop",
                                               reason="observations only")
                    sim=SyntheticSimulator(c,initial_posterior_samples=m["posterior_samples"])
                    h=sim.run(s,SimpleNamespace(decide=replay),seed=r["environment_seed"]).final_state
                    key=(top,gs,tuple(sorted(h.observations.items())),y["plan"][1],x["plan"][1])
                    info=groups.setdefault(key,dict(count=Counter(),cfg=cfg,loss=x["loss"],gap=x["regret"]))
                    assert abs(info["loss"]-x["loss"])+abs(info["gap"]-x["regret"])<1e-7
                    info["count"][seed]+=1
                break
    for key,info in groups.items():
        yield key,info,False
        if key[0]=="fanout":
            for p in (.5,.75,.95):
                for a in (.7,.9,.98):
                    if (p,a)!=(.75,.9):
                        cfg=replace(info["cfg"],propagation=p,sensitivity=a,specificity=a)
                        yield key,dict(cfg=cfg,count={}),True


def solve(item):
    (top,gs,obs,k,j),info,grid=item
    cfg=info["cfg"]
    s,c=make_scenario(top,cfg,graph_seed=gs)
    for v,y in obs:
        s.record_verification(v,y)
    out=compare(s,c,k,j)
    if not grid:
        assert out["switch"] and abs(out["local"][0]-info["gap"])<1e-7
        assert abs(snapshot(s,c)[0].loss-info["loss"])<1e-7
    return dict(top=top,graph=gs,obs=obs,count=info["count"],grid=grid,
                propagation=cfg.propagation,accuracy=cfg.sensitivity,**out)


def run(stem,smoke):
    def path(ext):
        return Path(stem+"."+ext)
    if any(Path(stem).parent.glob(Path(stem).name+".*")):
        raise FileExistsError(stem)
    args=list(histories())
    if smoke:
        args=args[:1]
    m=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
           pid=os.getpid(),source_sha256=_source_digest(),status="running",smoke=smoke,
           seeds=[61,62],total=len(args),completed=0,workers=1 if smoke else 8,
           inputs=["results/check_v0931_dev"+str(s) for s in (61,62)])
    def save():
        path("manifest.json").write_text(json.dumps(m,indent=2))
    save()
    rows=[]
    with path("errors.jsonl").open("x") as err,path("jsonl").open("x") as f:
        try:
            with ProcessPoolExecutor(m["workers"]) as pool:
                for r in pool.map(solve,args):
                    rows.append(r)
                    print(json.dumps(r,allow_nan=False),file=f,flush=True)
                    m["completed"]=len(rows)
                    save()
                    print(len(rows),len(args),r["top"],r["local"],r["full"],flush=True)
            stats=dict(histories=sum(not x["grid"] for x in rows),
                       grid=sum(x["grid"] for x in rows),
                       tasks=sum(sum(x["count"].values()) for x in rows))
            assert len(rows)==len(args)
            if not smoke:
                assert stats["tasks"]==110 and stats["grid"]==16
            path("summary.json").write_text(json.dumps(stats,indent=2))
            assert m["source_sha256"]==_source_digest()
            m.update(status="complete")
        except BaseException:
            m.update(status="failed")
            print(json.dumps(dict(error=traceback.format_exc())),file=err)
            raise
        finally:
            save()
    print("DONE",stats,flush=True)


if __name__=="__main__":
    run(sys.argv[1],"--smoke" in sys.argv)
