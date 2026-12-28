"""Audit the frozen panel and all development outcomes, never request another completion."""
from collections import Counter
from pathlib import Path
import json
from math import comb
from hashlib import sha256
import numpy as np
from .op_trial import SEED,STEPS,BUDGET,summarize,seed
from .op_sample import splits,load
from .tau_tasks import WRITES,PIN
from .live_budget import count_at
from .op_policy import approval,assent,routes


def replay(p,split,panels):
    def read(f):
        return json.loads((p/f).read_text())
    m=read("manifest.json")
    s=read("summary.json")
    raw=(p/"panel.jsonl").read_bytes()
    rows=list(map(json.loads,raw.splitlines()))
    assert m["done"]==m["total"]==s["n"]==len(rows)
    assert m["seed"]==SEED and m["source"]==PIN
    assert m["phase"]==split and m["tasks"]==panels[split][:len(rows)]
    assert m["k"]==2 and m["deadline"]==BUDGET and m["steps"]==STEPS
    assert not (p/"errors.jsonl").read_bytes()
    job=p.with_suffix(".job").read_text()
    assert m["commit"] in job and f'PID={m["pid"]}' in job
    assert "passed" in p.with_suffix(".tests.log").read_text()
    assert "DONE " in p.with_suffix(".smoke.log").read_text()
    assert "Traceback" not in p.with_suffix(".log").read_text()
    check=summarize(rows,m["arms"])
    for key in ("vs","half_vs","same_count"):
        assert s[key]==check[key]
    for a,v in check["arms"].items():
        assert all(s["arms"][a][k]==u for k,u in v.items())
    for t,r in zip(m["tasks"],rows):
        assert all(r[k]==v for k,v in t.items())
        assert sorted(r["arms"])==sorted(m["arms"])==sorted(r["order"])
        for a,x in r["arms"].items():
            assert sum(q=="agent" for q,b in x["hist"])==x["steps"]<=STEPS
            assert not x["y"] or x["s"]<=BUDGET
            cnt=Counter()
            for call in x["calls"]:
                k=call["role"]
                assert call["seed"]==seed(SEED,t["id"],k,cnt[k])
                cnt[k]+=1
                assert call["model"] in m["models"]
                assert split!="hold" or not call["cached"]
            assert x["review"]==cnt["judge"]+cnt["propose"]<=2
    return rows,m["arms"],dict(n=len(rows),sha256=sha256(raw).hexdigest(),sha=m["commit"],pid=m["pid"])


def inspect(rows,arms,cat):
    rng=np.random.default_rng(SEED)
    n=len(rows)
    perm=np.argsort(rng.random((2048,n)),axis=1)
    boot=rng.integers(n,size=(5000,n))
    def ci(v):
        return [round(float(x),5) for x in [v.mean(),*np.quantile(v[boot].mean(axis=1),[.025,.975])]]
    def array(a,key):
        return np.array([r["arms"][a][key] for r in rows])
    target=arms[-1]
    stats={}
    profiles={}
    for a in arms:
        t,y,k=[array(a,key) for key in ("s","y","review")]
        scores=count_at(t,y,k,perm,200,16)
        auc=y*np.maximum(0,1-t/BUDGET)
        c=Counter()
        group={}
        for r in rows:
            gt=[v for v in cat[r["index"]].actions if v.name in WRITES]
            label=gt[0].name.split("_")[0]
            g=group.setdefault(label,[0,0,0])
            z=r["arms"][a]
            g[0]+=1
            g[1]+=z["y"]
            g[2]+=int(z["writes"]>0)
            h=z["hist"]
            c["write_task"]+=int(z["writes"]>0)
            c["no_write"]+=int(not z["writes"])
            c["inline"]+=int(z["reason"]=="stop" and h[-1][1].strip()!="###STOP###")
            c["failed_after_change"]+=int(z["writes"]>0 and not z["y"])
            for i,(q,b) in enumerate(h):
                if q=="agent" and b["name"] in WRITES:
                    c["unpaired"]+=int(i<2 or h[i-1][0]!="customer" or not (approval(h[i-1][1]) or assent(h[i-1][1])))
                    if i+1<len(h) and h[i+1][0]=="tool" and not h[i+1][1].lower().startswith("error"):
                        c["accepted"]+=1
                    c["extra_write_type"]+=int(b["name"] not in [v.name for v in gt])
            for i,(q,b) in enumerate(h):
                if q!="agent" or b["name"]!="respond" or i+1>=len(h):
                    continue
                text=b["kwargs"]["content"]
                if not (text.startswith("Nothing has been changed. Please check all") or
                        text.startswith("I have not submitted this request yet. Please check")):
                    continue
                c["ticket_sent"]+=1
                reply=h[i+1][1]
                if "###STOP###" in reply:
                    c["ticket_stop"]+=1
                    if reply.strip().lower().startswith("yes"):
                        c["stop_with_yes"]+=1
                elif (approval(reply) or assent(reply)):
                    c["nonterminal_assent"]+=1
                    if i+2<len(h) and h[i+2][0]=="agent" and h[i+2][1]["name"] in WRITES:
                        c["followed"]+=1
            for ev in z["trace"]:
                c[ev["kind"]]+=1
                if ev["kind"] in ("reserve","audit"):
                    j=STEPS-ev["steps"]
                    late=sum(q=="customer" for q,x in h[:1+2*j])>=5
                    args=(ev["q"],ev["seconds"],ev["steps"],late)
                    yes=routes(*args,True)
                    no=routes(*args,False)
                    c["rank_flip"]+=int((yes[1]>yes[0])!=(no[1]>no[0]))
        stats[a]=dict(seconds=round(float(t.sum()),5),reviews=int(k.sum()),
            cuts=[int((y*(t<=b)).sum()) for b in (10,15,20)],
            within=round(float(scores.mean()),5),area=round(float(auc.mean()),5),
            coverage=c,groups=group)
        profiles[a]=(t,y,k,scores,auc)
    t,y,k,scores,auc=profiles[target]
    for a,(u,z,w,price,area) in profiles.items():
        if a==target:
            continue
        small=min(int((y>z).sum()),int((y<z).sum()))
        disc=int((y!=z).sum())
        exact=min(1,2*sum(comb(disc,i) for i in range(small+1))/2**disc)
        stats[a].update(dt=ci(t-u),dk=ci(k-w),diff_area=ci(auc-area),
                        diff_budget=round(float((scores-price).mean()),5),p=round(exact,6))
    for a,b in [("v19","noExit19"),("v14","noKeep14"),("v19","noKeep19"),("v14","v13"),("v19","v14")]:
        if a not in arms or b not in arms:
            continue
        d=array(a,"y")-array(b,"y")
        stats[a]["vs_"+b]=dict(wtl=[int((d>0).sum()),int((d==0).sum()),int((d<0).sum())],
                               delta=ci(d),same_history=sum(r["arms"][a]["hist"]==r["arms"][b]["hist"] for r in rows))
    return stats


def main():
    root=Path("results/external_tau_59a200c")
    panels=splits(root)
    cat=load(root)["retail/train"]
    result={"ledger":{}}
    for name in [f"op{i}" for i in range(10,20)]+["opH"]:
        hold=name=="opH"
        rows,arms,result["ledger"][name]=replay(Path("results/dav_live_"+name),"hold" if hold else "dev",panels)
        if hold or name=="op19":
            result[name]=inspect(rows,arms,cat)
    print(json.dumps(result))


if __name__=="__main__":
    main()
