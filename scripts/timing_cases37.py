"""Recover unique observable fanout timing histories, then compare full laws."""
import sys,json,os,subprocess,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from dav.benchmark_runtime import _source_digest
from dav.timing_audit37 import evaluate

def conditions():
    out={}
    for variant in ("","_weighted"):
        for seed in (61,62):
            p=f"results/pair_v0936_dev{variant}{seed}"
            m=json.load(open(p+".manifest.json"))
            assert m["commit"]=="3649ab736c24c2b839293fe0c6f26c73fa0431e9" and m["status"]=="complete"
            assert not Path(p+".errors.jsonl").stat().st_size
            for r in map(json.loads,open(p+".jsonl")):
                if r["topology"]!="fanout": continue
                trace=r["arms"]["sharp"]["trace"]
                for i,t in enumerate(trace):
                    if t.get("conflict"): break
                    a,b=t["v1"],t["plan"]
                    if {a[0],b[0]}!={"verify","recover"} or a[1]!=b[1]: continue
                    prefix=[[x["plan"][0],x["plan"][1],y["loss"]] for x,y in zip(trace[:i],trace[1:i+1])]
                    key=json.dumps([prefix,r.get("weights"),a,b])
                    z=out.setdefault(key,dict(prefix=prefix,weights=r.get("weights"),ref=b,alt=a,
                        counts=[0,0],config=m["scenarios"]["derived_v5_r10_txn"]))
                    # Rebuild the menu from this state even after verification.
                    # Its original opening has already been charged on the real path.
                    charged=sum(v["spent"] for v in trace[:i+1])
                    assert z.setdefault("charged",charged)==charged
                    z["counts"][seed-61]+=1
                    break
    rows=list(out.values())
    assert len(rows)==5 and sum(sum(x['counts']) for x in rows)==81
    return rows

def main(root,smoke):
    def path(s): return Path(root+"."+s)
    if any(path("").parent.glob(path("").name+"*")): raise FileExistsError(root)
    rows=conditions()
    if smoke: rows=[next(x for x in rows if x['ref']==["recover","D2@v1"] and not x["weights"])]
    sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    m=dict(commit=sha,source_sha256=_source_digest(),pid=os.getpid(),smoke=smoke,
           total=len(rows),completed=0,seeds=[61,62],workers=len(rows),rate=32,
           status="running",input="results/pair_v0936_dev")
    def save(): path("manifest.json").write_text(json.dumps(m,indent=2))
    save()
    result=[]
    with path("errors.jsonl").open("x") as err,path("jsonl").open("x") as f:
        try:
            with ProcessPoolExecutor(len(rows)) as pool:
                jobs={pool.submit(evaluate,x):i for i,x in enumerate(rows)}
                for job in as_completed(jobs):
                    r=job.result()
                    r["index"]=jobs[job]
                    print(json.dumps(r,allow_nan=False),file=f,flush=True)
                    result.append(r)
                    m["completed"]+=1
                    save()
                    print("OK",r["index"],r["gap"],r["wide_gap"],flush=True)
            assert m["completed"]==len(rows) and m["source_sha256"]==_source_digest()
            assert subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==sha
            tab={}
            for u in ("limited","open","guard","priced"):
                z=[r["runs"][u] for r in result]
                tab[u]={k:sum(x[k] for x in z) for k in ("checks","switched","oracle","interrupted","extra","expanded")}
            path("summary.json").write_text(json.dumps(tab,indent=2))
            m["status"]="complete"
        except BaseException:
            print(json.dumps(dict(error=traceback.format_exc())),file=err)
            m["status"]="failed"
            raise
        finally:
            save()
    print("DONE",len(result),sum(sum(x['counts']) for x in result),flush=True)

if __name__=="__main__":
    main(sys.argv[1],"--smoke" in sys.argv)
