"""All-threshold certification, dominance and frozen first-action probes."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,os,subprocess,sys,traceback
from pathlib import Path
from time import perf_counter_ns
from dav.benchmark_runtime import _source_digest
from dav.scenarios import ScenarioConfig,make_scenario
from dav.pair_v0932 import EPS,reserve
from dataclasses import replace
from itertools import product
from dav.pair_v0936 import Ordered,MODES
from dav.pair_v0935 import Sensitive
from dav.excess_audit36 import reference,check,forced
from dav.tail_exact35 import exact
from dav.source_audit32 import snapshot,action,winner,terminal,edges
from dav.depth_cases34 import PARAMETERS,example

ARMS=("tail",)+MODES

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

def archived(i,row):
    if row["top"]=="constructed":
        return example(row["percent"])
    cfg=ScenarioConfig(**row["config"]) if i==35 else ScenarioConfig(
        recovery_mode="derived",recovery_semantics="transactional",
        verification_budget=5,recovery_budget=10,propagation=row["propagation"],
        sensitivity=row["accuracy"],specificity=row["accuracy"])
    s,c=make_scenario("random_dag" if i==35 else row["top"],cfg,graph_seed=row["graph"])
    for v,y in row["obs"]:
        s.record_verification(v,y)
    return s,c

def diagnose(i,row):
    s,c=make_scenario("fanout",ScenarioConfig(**row["config"]),graph_seed=0)
    states=[s]
    for j,(kind,v) in enumerate(row["prefix"]):
        states=[child for state in states for p,child,_,_ in edges(state,c,kind,v)
                if p>0 and abs(terminal(child,c)[0]-row["loss"][j+1])<1e-7]
    assert len(states)==1
    t=states[0]
    m,_,q=snapshot(t,c)
    assert list(action(m,q,winner(q))[1:])==row["ref"]
    a,b=[forced(t,c,*row[u]) for u in ("alt","ref")]
    return dict(index=i,group="probe",state=row,**reference(a,b))

def evaluate(i,row):
    if i>=252:
        return diagnose(i,row)
    old=i<36
    if old:
        s,c=archived(i,row)
        m=dict(index=i,group="old" if i<25 else "family" if i<35 else "focus",
               percent=row.get("percent"),top=row["top"],grid=row["grid"])
    else:
        s,c=example(row["percent"])
        c=replace(c,targets=tuple(replace(t,error_loss=w) for t,w in zip(c.targets,row["weights"])))
        m=dict(index=i,group="factorial",**row)
    root,v,q=snapshot(s,c)
    k,j=winner(v),winner(q)
    fire=bool(0<k<len(root.d) and 0<j<len(root.d) and k!=j)
    m.update(fire=fire)
    if not fire:
        assert not old
        return m
    ids=[root.law.sources[t] for t in (k,j)]
    if old:
        assert ids==[row["k"],row["j"]]
        a,b=row["old"],row["new"]
    else:
        a,b=[exact(s,c,u) for u in ids]
    m.update(sources=ids,**reference(a,b))
    limit=32*len(s.graph.logical_nodes)
    metrics=m["runs"]={}
    for u in ARMS[i%5:]+ARMS[:i%5]:
        seen=[]
        def observe(x,y):
            check(x,a)
            check(y,b)
            seen.append(1)
        p=(Sensitive if u=="tail" else Ordered)(c,limit,u,observe)
        start=perf_counter_ns()
        act=p.decide(s)
        dt=perf_counter_ns()-start
        z=p.log[0]
        assert z["conflict"] and act.version_id==ids[1-z["retain"]]
        assert p.used+reserve(s)<=limit
        assert len(seen)==1+z["expanded"]+z["closed"]
        safe=m["cv"] if u=="tail" else m["fosd"] if u=="point" else m["eligible"]
        assert not z["retain"] or safe
        keys=("retain","abstain","reason","extra","expanded","closed","reused","narrow","order_max")
        metrics[u]=dict(ns=dt,checks=len(seen),**{k:z.get(k,0) for k in keys})
    return m

def probes():
    out={}
    for seed in (61,62):
        p=f"results/pair_v0935_dev{seed}"
        info=json.load(open(p+".manifest.json"))
        assert info["status"]=="complete" and info["commit"]=="329518dfc75334d668839ccf981e28578740ed06"
        for r in map(json.loads,open(p+".jsonl")):
            if r["topology"]!="fanout":
                continue
            a,b=[r["arms"][u]["trace"] for u in ("fast","tail")]
            j=next((h for h,(x,y) in enumerate(zip(a,b)) if x["plan"]!=y["plan"]),None)
            if j is None:
                continue
            z=out.setdefault(j,dict(config=info["scenarios"]["derived_v5_r10_txn"],
                prefix=[t["plan"] for t in b[:j]],alt=a[j]["plan"],ref=b[j]["plan"],
                loss=[t["loss"] for t in b[:j+1]],counts=[0,0]))
            assert z["alt"]==a[j]["plan"] and z["ref"]==b[j]["plan"]
            assert z["prefix"]==[t["plan"] for t in b[:j]]
            assert all(abs(x-y["loss"])<EPS for x,y in zip(z["loss"],b))
            z["counts"][seed-61]+=1
    assert sorted(out)==[1,2,3]
    return [(251+k,x) for k,x in out.items()]

def main(root,smoke):
    def path(ext):
        return Path(root+"."+ext)
    if any(path("").parent.glob(path("").name+"*")):
        raise FileExistsError(root)
    source="results/source_audit_v0932_dev"
    prev="results/tail_v0935_dev"
    ref=json.load(open(prev+".manifest.json"))
    assert ref["status"]=="complete" and not Path(prev+".errors.jsonl").stat().st_size
    assert ref["commit"]=="329518dfc75334d668839ccf981e28578740ed06"
    inputs=list(map(json.loads,open(source+".jsonl")))
    assert len(inputs)==25
    inputs.extend(dict(top='constructed',grid=False,percent=p,k='B@v1',j='C@v1') for p in PARAMETERS)
    inputs.append(focus())
    results={r['index']:r for r in map(json.loads,open(prev+".jsonl"))}
    tasks=[(i,dict(row,old=results[i]['old'],new=results[i]['new'])) for i,row in enumerate(inputs)]
    tasks.extend((36+i,dict(weights=(a,b,c),percent=p)) for i,(a,b,c,p) in
                 enumerate(product((4,5,6),(8,9,10),(12,13,14),range(5,41,5))))
    tasks.extend(probes())
    assert len(tasks)==255
    if smoke:
        tasks=[tasks[i] for i in (0,31,34,36,146)]
    tasks.sort(key=lambda x:x[0]<252 and not 18<=x[0]<25)
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    m=dict(commit=head,pid=os.getpid(),workers=1 if smoke else 10,source_sha256=_source_digest(),
           seeds=ref["seeds"],input=prev,policies=ARMS,rate=32,total=len(tasks),completed=0,
           smoke=smoke,status="running",qmin=[0,.05,.5,.75,1.],beta=.1)
    def save():
        path("manifest.json").write_text(json.dumps(m,indent=2))
    data=[]
    save()
    with path("errors.jsonl").open("x") as err,path("jsonl").open("x") as output:
        try:
            with ProcessPoolExecutor(m["workers"]) as pool:
                jobs=[pool.submit(evaluate,i,row) for i,row in tasks]
                for future in as_completed(jobs):
                    row=future.result()
                    data.append(row)
                    print(json.dumps(row,allow_nan=False),file=output,flush=True)
                    m["completed"]=len(data)
                    save()
                    print(len(data),len(tasks),row["index"],row["group"],flush=True)
            assert len({r["index"] for r in data})==len(tasks)
            table={}
            for name in ("old","family","factorial","focus"):
                rows=[r for r in data if r["group"]==name]
                fire=[r for r in rows if r["fire"]]
                values=table[name]=dict(n=len(rows),fired=len(fire),
                    eligible=sum(r["eligible"] for r in fire),point=sum(r["fosd"] for r in fire),arms={})
                for u in ARMS:
                    swaps=[r for r in fire if r["runs"][u]["retain"]]
                    values["arms"][u]=dict(changes=len(swaps),unsafe=sum(not r["eligible"] for r in swaps),
                        savings=sum(-r["g"] for r in swaps),unresolved=sum(r["runs"][u]["abstain"] for r in fire))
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
    print("DONE",m["completed"],table["factorial"]["n"],table["factorial"]["fired"],flush=True)


if __name__=="__main__":
    main(sys.argv[1],"--smoke" in sys.argv)
