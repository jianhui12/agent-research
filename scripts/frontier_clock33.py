"""Matched wall-clock availability of certified source corrections."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,os,subprocess,sys,traceback
from math import log
from pathlib import Path
from time import perf_counter_ns
from dav.benchmark_runtime import _source_digest
from dav.scenarios import ScenarioConfig,make_scenario
from dav.pair_v0932 import EPS,reserve
from dav.pair_v0933 import Guided,make

MODES=("cert","cap","gain","rate")
GRID=(.1,.25,.5,1.,2.,5.,10.)


def duration_score(t,correct):
    return log(10/max(.05,min(t,10.)))/log(200.) if correct else 0.


def balanced(i,r):
    return [MODES[(v+i+r)%4] for v in (0,1,3,2)]


def case(i,row,smoke):
    cfg=ScenarioConfig(recovery_mode="derived",recovery_semantics="transactional",
        verification_budget=5,recovery_budget=10,propagation=row["propagation"],
        sensitivity=row["accuracy"],specificity=row["accuracy"])
    s,c=make_scenario(row["top"],cfg,graph_seed=row["graph"])
    for v,y in row["obs"]:
        s.record_verification(v,y)
    limit=32*len(s.graph.logical_nodes)
    g,f,_=row["full"]
    eligible=g< -EPS and f>EPS
    warm={}
    checks={}
    def check(a,b):
        for vec,key in ((a,"old"),(b,"new")):
            j,p,_=row[key]["full"]
            l,u,x,y=vec
            assert l-EPS<=j<=u+EPS and x-EPS<=p<=y+EPS
        checks[mode]+=1
    # Instrumented dry run. Validation has no input to scheduling.
    for mode in balanced(i,0):
        checks[mode]=0
        policy=Guided(c,limit,"replay" if mode=="cert" else mode,check)
        policy.decide(s)
        z=policy.log[0]
        assert z["conflict"] and z["original"][1]==row["k"] and z["proposal"][1]==row["j"]
        assert abs(z["local"]-row["local"][0])<1e-7
        assert checks[mode]>0 and z["retain"]<=int(eligible)
        warm[mode]=z
    rounds=[]
    for r in range(1 if smoke else 4):
        d={}
        for mode in balanced(i,r):
            policy=make(mode,c,limit)
            start=perf_counter_ns()
            action=policy.decide(s)
            elapsed=perf_counter_ns()-start
            z=policy.log[0]
            assert action.version_id==(row["k"] if z["retain"] else row["j"])
            assert z["retain"]<=int(eligible) and policy.used+reserve(s)<=limit
            assert all(z[k]==warm[mode][k] for k in ("bounds","extra","retain","abstain"))
            d[mode]=dict(ns=elapsed,retain=z["retain"],abstain=z["abstain"],used=policy.used,
                     extra=z["extra"],score=duration_score(elapsed*1e-9,z["retain"]))
        rounds.append(d)
    return dict(index=i,top=row["top"],accuracy=row["accuracy"],propagation=row["propagation"],
       grid=row["grid"],eligible=eligible,validations=checks,rounds=rounds,
       bounds={u:warm[u]["bounds"] for u in MODES})


def main(root,smoke):
    def path(ext):
        return Path(root+"."+ext)
    if any(path("").parent.glob(path("").name+"*")):
        raise FileExistsError(root)
    inp="results/source_audit_v0932_dev"
    ref=json.load(open(inp+".manifest.json"))
    assert ref["status"]=="complete" and not Path(inp+".errors.jsonl").stat().st_size
    assert ref["commit"]=="3636c5f463ee9530d9abdc1effeaf2278db1b368"
    tasks=list(enumerate(map(json.loads,open(inp+".jsonl"))))
    assert len(tasks)==ref["completed"]==25
    if smoke:
        tasks=tasks[:1]
    tasks.sort(key=lambda item:item[1]["top"]!="random_dag")
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    m=dict(commit=head,pid=os.getpid(),workers=1 if smoke else 8,source_sha256=_source_digest(),
           seeds=ref["seeds"],input=inp,policies=MODES,rate=32,repeats=1 if smoke else 4,
           seconds=GRID,score_range=[.05,10.],total=len(tasks),completed=0,smoke=smoke,status="running")
    def save():
        path("manifest.json").write_text(json.dumps(m,indent=2))
    data=[]
    save()
    with path("errors.jsonl").open("x") as err,path("jsonl").open("x") as output:
        try:
            with ProcessPoolExecutor(m["workers"]) as pool:
                jobs=[pool.submit(case,i,row,smoke) for i,row in tasks]
                for future in as_completed(jobs):
                    row=future.result()
                    data.append(row)
                    print(json.dumps(row,allow_nan=False),file=output,flush=True)
                    m["completed"]=len(data)
                    save()
                    print(len(data),len(tasks),row["index"],row["top"],flush=True)
            eligible=[x for x in data if x["eligible"]]
            assert len({x["index"] for x in data})==m["total"]
            assert smoke or len(eligible)==22
            table={}
            for u in MODES:
                cols=[r[u] for x in eligible for r in x["rounds"]]
                table[u]=dict(eligible=len(eligible),repeats=m["repeats"],
                     auc=sum(x["score"] for x in cols)/len(cols),
                     coverage=sum(x["retain"] for x in cols)/len(cols),
                     by_deadline=[sum(x["retain"] and x["ns"]<=d*1e9 for x in cols)/len(cols) for d in GRID])
            path("summary.json").write_text(json.dumps(table,indent=2))
            assert _source_digest()==m["source_sha256"]
            assert subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==head
            m["status"]="complete"
        except BaseException:
            print(json.dumps(dict(error=traceback.format_exc())),file=err)
            m["status"]="failed"
            raise
        finally:
            save()
    print("DONE",m["completed"],len(eligible),m["repeats"],flush=True)


if __name__=="__main__":
    main(sys.argv[1],"--smoke" in sys.argv)
