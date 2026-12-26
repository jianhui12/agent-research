"""Matched wall-clock availability of certified source corrections."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,os,subprocess,sys,traceback
from math import log
from pathlib import Path
from time import perf_counter_ns
from dav.benchmark_runtime import _source_digest
from dav.scenarios import ScenarioConfig,make_scenario
from dav.pair_v0932 import EPS,reserve
from dav.pair_v0934 import Adaptive,make
from dav.depth_cases34 import PARAMETERS,example,differential

MODES=("step","width","rate","floor","early")
GRID=(.1,.25,.5,1.,2.,5.,10.)


def duration_score(t,correct):
    return log(10/max(.05,min(t,10.)))/log(200.) if correct else 0.


def balanced(i,r):
    return [MODES[(v+i+r)%5] for v in (0,1,4,2,3)]


def case(i,row,smoke):
    built=row["top"]=="constructed"
    if built:
        s,c=example(row["percent"])
    else:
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
    for mode in balanced(i,0):
        checks[mode]=0
        policy=make(mode,c,limit) if mode=="step" else Adaptive(c,limit,mode,check)
        policy.decide(s)
        z=policy.log[0]
        assert z["conflict"] and z["original"][1]==row["k"] and z["proposal"][1]==row["j"]
        assert abs(z["local"]-row["local"][0])<1e-7
        if mode=="step":
            if not z["abstain"]:
                assert abs(z["backup"]-row["backup"])<1e-7
        else:
            assert checks[mode]==1+z["expanded"]+z["closed"] and z["retain"]<=int(eligible)
        warm[mode]=z
    rounds=[]
    for r in range(1 if smoke else 5):
        d={}
        for mode in balanced(i,r):
            policy=make(mode,c,limit)
            start=perf_counter_ns()
            action=policy.decide(s)
            elapsed=perf_counter_ns()-start
            z=policy.log[0]
            assert action.version_id==(row["k"] if z["retain"] else row["j"])
            assert policy.used+reserve(s)<=limit
            assert all(z.get(k)==warm[mode].get(k) for k in ("bounds","extra","retain","abstain"))
            d[mode]=dict(ns=elapsed,retain=z["retain"],abstain=z["abstain"],used=policy.used,
                     extra=z["extra"],score=duration_score(elapsed*1e-9,z["retain"] and eligible))
        rounds.append(d)
    return dict(index=i,top=row["top"],accuracy=row["accuracy"],propagation=row["propagation"],
       grid=row["grid"],eligible=eligible,validations=checks,rounds=rounds,percent=row.get("percent"),
       full=row["full"],backup=row["backup"],strict=(g< -EPS and row["backup"]>EPS),
       levels={u:{k:warm[u][k] for k in ("level","expanded","closed","proved")} for u in MODES[1:]},
       bounds={u:warm[u]["bounds"] for u in MODES[1:]})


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
    tasks.extend((25+k,differential(p)) for k,p in enumerate(PARAMETERS))
    if smoke:
        tasks=[tasks[0],tasks[-1]]
    tasks.sort(key=lambda item:item[1]["top"]!="random_dag")
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    m=dict(commit=head,pid=os.getpid(),workers=1 if smoke else 8,source_sha256=_source_digest(),
           seeds=ref["seeds"],input=inp,policies=MODES,rate=32,repeats=1 if smoke else 5,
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
            eligible=[x for x in data if x["eligible"] and x["index"]<25]
            artificial=[x for x in data if x["eligible"] and x["index"]>=25]
            assert len(artificial)==(1 if smoke else 6)
            assert len({x["index"] for x in data})==m["total"]
            assert smoke or len(eligible)==22
            table={}
            for u in MODES:
                cols=[r[u] for x in eligible for r in x["rounds"]]
                table[u]=dict(constructed_correct=sum(x["rounds"][0][u]["retain"] for x in artificial),
                     wrong=sum(x["rounds"][0][u]["retain"] for x in data if not x["eligible"]),
                     eligible=len(eligible),repeats=m["repeats"],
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
    print("DONE",m["completed"],len(eligible),len(artificial),m["repeats"],flush=True)


if __name__=="__main__":
    main(sys.argv[1],"--smoke" in sys.argv)
