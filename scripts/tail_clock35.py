"""Same-deadline comparison at frozen conflicts, with independent terminal summation."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,os,subprocess,sys,traceback
from math import log
from pathlib import Path
from time import perf_counter_ns
from dav.benchmark_runtime import _source_digest
from dav.scenarios import ScenarioConfig,make_scenario
from dav.pair_v0932 import EPS,reserve
from dav.pair_v0934 import Adaptive
from dav.pair_v0935 import Sensitive,make
from dav.tail_exact35 import exact,validate
from dav.depth_cases34 import PARAMETERS,example
from tail_fraction35 import exact as rational

MODES=("early","naive","cover","tail")
GRID=(.1,.25,.5,1.,2.,5.,10.)

def balanced(i,r):
    return [MODES[(v+i+r)%4] for v in (0,1,3,2)]

def duration_score(t,correct):
    return log(10/max(.05,min(t,10.)))/log(200.) if correct else 0.

def focus():
    root="results/pair_v0934_dev61"
    m=json.load(open(root+".manifest.json"))
    assert m["commit"]=="3fac9437ecd66f47a03df0c3f52b94919e42e9ac" and m["status"]=="complete"
    assert not Path(root+".errors.jsonl").stat().st_size
    r=next(x for x in map(json.loads,open(root+".jsonl")) if x["episode"]==91 and x["topology"]=="random_dag")
    tr=r["arms"]["early"]["trace"]
    return dict(top="case91",graph=r["graph_seed"],config=m["scenarios"]["derived_v5_r10_txn"],
                obs=[(t["plan"][1],"fail") for t in tr[:4]],k=tr[4]["original"][1],
                j=tr[4]["proposal"][1],loss=tr[4]["loss"],grid=False)

def case(i,row,smoke):
    if row["top"]=="constructed":
        s,c=example(row["percent"])
    else:
        cfg=ScenarioConfig(**row["config"]) if i==35 else ScenarioConfig(
            recovery_mode="derived",recovery_semantics="transactional",
            verification_budget=5,recovery_budget=10,propagation=row["propagation"],
            sensitivity=row["accuracy"],specificity=row["accuracy"])
        s,c=make_scenario("random_dag" if i==35 else row["top"],cfg,graph_seed=row["graph"])
        for v,y in row["obs"]:
            s.record_verification(v,y)
    limit=32*len(s.graph.logical_nodes)
    a,b=[exact(s,c,row[k]) for k in ("k","j")]
    if i<25:
        for ref,key in ((a,"old"),(b,"new")):
            j,p,_=row[key]["full"]
            assert abs(ref["j"]-j)<1e-7 and abs(ref["fail"]-p)<1e-7
    elif i<35:
        x,y,_,_,u,v=rational(row["percent"])
        for ref,law,risk in ((a,x,u),(b,y,v)):
            assert abs(ref["risk"]-float(risk))<1e-8
            assert all(abs(float(law[t])-p)<EPS for t,p in zip(ref["support"],ref["prob"]))
    dual=a["j"]<b["j"]-EPS and a["fail"]<b["fail"]-EPS
    eligible=dual and a["risk"]<=b["risk"]+EPS
    warm={}
    checks={}
    def check(x,y):
        validate(x,a)
        validate(y,b)
        checks[mode]+=1
    for mode in balanced(i,0):
        checks[mode]=0
        policy=(Adaptive if mode=="early" else Sensitive)(c,limit,mode,check)
        policy.decide(s)
        z=policy.log[0]
        assert z["conflict"] and z["original"][1]==row["k"] and z["proposal"][1]==row["j"]
        assert i!=35 or abs(z["loss"]-row["loss"])<1e-7
        assert checks[mode]==1+z["expanded"]+z["closed"]
        if mode!="early":
            assert z["retain"]<=int(eligible)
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
            assert policy.used+reserve(s)<=limit
            assert all(z.get(k)==warm[mode].get(k) for k in ("bounds","tail_gap","extra","retain","abstain"))
            d[mode]=dict(ns=elapsed,retain=z["retain"],abstain=z["abstain"],used=policy.used,
                     extra=z["extra"],score=duration_score(elapsed*1e-9,z["retain"] and eligible))
        rounds.append(d)
    fields=("bounds","reason","tail_gap","risk","survival","guided","expanded","closed","v_open","v_bound")
    return dict(index=i,top=row["top"],accuracy=row.get("accuracy"),propagation=row.get("propagation"),
       grid=row["grid"],eligible=eligible,dual=dual,validations=checks,rounds=rounds,percent=row.get("percent"),
       old=a,new=b,detail={u:{k:warm[u].get(k) for k in fields} for u in MODES})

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
    tasks.extend((25+k,dict(top='constructed',grid=False,percent=p,k='B@v1',j='C@v1')) for k,p in enumerate(PARAMETERS))
    tasks.append((35,focus()))
    if smoke:
        tasks=[tasks[0],tasks[26],tasks[34]]
    tasks.sort(key=lambda item:item[1]["top"] not in ("random_dag","case91"))
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    m=dict(commit=head,pid=os.getpid(),workers=1 if smoke else 8,source_sha256=_source_digest(),
           seeds=ref["seeds"],input=inp,policies=MODES,rate=32,repeats=1 if smoke else 4,alpha=.90,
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
            artificial=[x for x in data if x["eligible"] and 25<=x["index"]<35]
            assert len(artificial)==(1 if smoke else 4)
            assert len({x["index"] for x in data})==m["total"]
            assert len(eligible)>0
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
