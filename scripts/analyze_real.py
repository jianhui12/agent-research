"""Audit a completed, local seven-arm Qwen3 run. No inference or strategy imports."""
from collections import Counter
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def load(d):
    m=json.loads((d/"manifest.json").read_text())
    rows=list(map(json.loads,(d/"episodes.jsonl").read_text().splitlines()))
    summary=json.loads((d/"summary.json").read_text())
    assert m["status"]=="complete" and not (d/"errors.jsonl").stat().st_size
    assert m["total"]==m["completed"]==len(rows)
    assert m["records"]==7*len(rows)
    assert m["gpu_bytes"]>0 and m["model"]=="qwen3:8b"
    assert m["arms"]==["none","global","local","fast","v68","v75","v77"]
    assert list(summary)==m["arms"]
    assert (m["seed"],m["total"])==((19001,2) if m["smoke"] else (10061,36))
    assert (m["config"]["verification_budget"],m["config"]["recovery_budget"])==(5,10)
    assert m["requests"]==sum(len(r["calls"]) for r in rows)
    for ep,r in enumerate(rows):
        assert ep==r["episode"] and r["case"]==m["seed"]*1000+ep
        assert r["topology"]==("fanout","random_dag")[ep%2] and r["level"]==ep//2%3
        assert r["config"]==m["config"] and len(r["diagnostics"])==7
        assert [x["id"] for x in r["calls"]]==list(range(len(r["calls"])))
        assert [x["role"] for x in r["calls"][:7]]==["initial"]*7
        assert sorted(r["arms"])==sorted(m["arms"])
        assert set(range(7,r["online_calls"]))=={i for v in r["arms"].values() for i in v["ids"]}
        assert len({(x["prompt"],x["role"],x["node"],x["index"],x["seed"]) for x in r["calls"]})==len(r["calls"])
        for v in r["calls"]:
            seed=int(hashlib.sha256(f"{r['case']}|{v['role']}|{v['node']}|{v['index']}".encode()).hexdigest()[:7],16)
            assert v["seed"]==seed and v["input"]>=0 and v["output"]>0
        # In v0.10.0 fan-in 1 makes the random_dag backbone deterministic.
        parents=([None,0,0,0,1,2,3] if ep%2==0 else [None,0,1,2,3,3,3])
        truth={}
        for i,parent in enumerate(parents):
            k=f"D{i}"
            p=r["diagnostics"][i]
            g=r["calls"][i]
            assert k==p["node"]==g["node"] and g["value"]==p["output"]
            a,b,c=r["specs"][k]
            actual=a if parent is None else r["diagnostics"][parent]["output"]
            expected=a if parent is None else truth[f"D{parent}"]
            local=None if actual is None else actual*b+c
            truth[k]=expected*b+c
            assert truth[k]==p["oracle"] and p["local"]==local
            assert (p["output"]!=truth[k])==p["wrong"]
            assert (actual!=expected)==p["exposed"]==("intervened" in p)
            assert (p["output"] is None or p["output"]!=local)==p["local_wrong"]
        for arm in m["arms"]:
            a=r["arms"][arm]
            assert a["errors"]==sum(a["final"][k]!=truth[k] for k in ("D4","D5","D6"))
            assert a["j"]==20*a["errors"]+.25*(a["verify"]+a["recover"])
            assert a["failed"]==int(a["errors"]>0)
            assert 0<=a["verify"]<=5 and 0<=a["recover"]<=10 and 0<=a["ve"]<=224
            assert a["verify"]+a["recover"]==len(a["ids"])
            assert all(7<=k<r["online_calls"] for k in a["ids"])
            assert sum(t["act"]=="verify" for t in a["actions"])==a["verify"]
            assert sum(t.get("spent",0) for t in a["actions"])==a["recover"]
            assert all(a[k]==sum(r["calls"][i][k] for i in a["ids"]) for k in ("input","output","invalid"))
            assert all(k in a["final"] for k in r["specs"])
        assert r["arms"]["none"]["ids"]==[] and r["arms"]["global"]["recover"]==7
    for u in m["arms"]:
        a=[x["arms"][u] for x in rows]
        assert summary[u]["n"]==len(rows)
        assert summary[u]["success"]==sum(1-v["failed"] for v in a)
        assert abs(summary[u]["mean_j"]-np.mean([v["j"] for v in a]))<1e-9
    return m,rows


def stats(ds,boot):
    x=np.asarray(ds,float)
    q=x[boot].mean(1)
    return [x.mean(),*np.quantile(q,[.025,.975]),int(sum(x<0)),int(sum(x==0)),int(sum(x>0))]


def confusion(items,wrong):
    y=Counter()
    for x in items:
        if x["verify"] is None:
            y["invalid"]+=1
        else:
            flag=x["verify"]=="fail"
            y["tp" if flag and x[wrong] else "fp" if flag else "fn" if x[wrong] else "tn"]+=1
    return [y[k] for k in ("tp","fn","fp","tn","invalid")]


def event_metrics(arm_rows):
    checks=[e for x in arm_rows for e in x["actions"] if e["act"]=="verify"]
    def matrix(sub):
        data=[dict(verify=None if t["invalid"] else t["label"],wrong=t["wrong"]) for t in sub]
        return confusion(data,"wrong")
    counts=Counter()
    for x in arm_rows:
        last=None
        for e in x["actions"]:
            if e["act"]=="recover":
                reason="other"
                if last and last["act"]=="verify" and not last["invalid"] and last["label"]=="fail":
                    reason="true_alert" if last["wrong"] else "false_alert"
                counts[reason]+=1
                counts[reason+"_spent"]+=e["spent"]
                counts[reason+"_helped"]+=int(e["post"]<e["prior"])
                counts[reason+"_hurt"]+=int(e["post"]>e["prior"])
            last=e
    return dict(checks=matrix(checks),preceding=dict(counts),
                root=matrix([x for x in checks if x["node"]=="D0"]))


def root_metrics(rows,names):
    out={}
    for z in (False,True):
        group=[r for r in rows if r["diagnostics"][0]["wrong"]==z]
        out["wrong" if z else "correct"]=dict(
            n=len(group),
            success={u:sum(1-r["arms"][u]["failed"] for r in group) for u in names},
            recovered={u:sum(any(t["act"]=="recover" and t["node"]=="D0"
                for t in r["arms"][u]["actions"]) for r in group) for u in names},
            global_changed=sum(r["arms"]["global"]["final"]["D0"]!=r["diagnostics"][0]["output"]
                               for r in group),
            global_correct=sum(r["arms"]["global"]["final"]["D0"]==r["diagnostics"][0]["oracle"]
                               for r in group),
            root_checks=confusion([r["diagnostics"][0] for r in group],"wrong"))
    return out


def retry_metrics(rows):
    # Global redo may change the input to each descendant. Match on exact
    # equation first. Agreement is exploratory and must not affect decisions.
    pts=[]
    for r in rows:
        initial={x["node"]:x for x in r["calls"][:7]}
        audit={p["node"]:p for p in r["diagnostics"]}
        for i in r["arms"]["global"]["ids"]:
            x=r["calls"][i]
            orig=initial[x["node"]]
            p=audit[x["node"]]
            if orig["prompt"].split("Expression: ")[1]!=x["prompt"].split("Expression: ")[1]:
                continue
            if p["valid_input"] and orig["value"] is not None and x["value"] is not None:
                pts.append(dict(verify="fail" if orig["value"]!=x["value"] else "pass",
                                wrong=p["local_wrong"],retry_ok=x["value"]==p["local"],
                                verdict=p["verify"]))
    return dict(n=len(pts),disagreement=confusion(pts,"wrong"),
                audit=confusion([dict(verify=p["verdict"],wrong=p["wrong"]) for p in pts],"wrong"),
                saved=sum(p["retry_ok"] and p["wrong"] for p in pts),
                broken=sum(not p["retry_ok"] and not p["wrong"] for p in pts))


def results(m,rows):
    n=len(rows)
    boot=np.random.default_rng(10061).integers(0,n,size=(10000,n))
    out=dict(cases=n)
    names=m["arms"]
    out["arms"]={}
    for u in names:
        a=[r["arms"][u] for r in rows]
        rec=Counter()
        for r in a:
            rec.update(r["recovery"])
        times=[r["initial"]["seconds"]+x["planning_s"]+x["seconds"] for r,x in zip(rows,a)]
        action=Counter((e["act"],e["node"]) for x in a for e in x["actions"])
        events=[e for x in a for e in x["actions"] if e["act"]=="recover"]
        b=dict(success=sum(1-x["failed"] for x in a),j=np.mean([x["j"] for x in a]),
               q=sum(x["verify"] for x in a),r=sum(x["recover"] for x in a),
               tokens=sum(x["input"]+x["output"] for x in a),
               calls=sum(len(x["ids"]) for x in a),recovery=dict(rec),
               time=float(sum(times)),p95=np.quantile(times,.95),
               secs_plan=sum(x["planning_s"] for x in a),
               sources={k[1]:v for k,v in action.items() if k[0]=="recover"},
               wides=sum(e["scope"]>=3 for e in events),
               root_checks=action["verify","D0"],target_errors=sum(x["errors"] for x in a))
        for ref in names:
            if ref==u:
                continue
            base=[r["arms"][ref] for r in rows]
            b[ref]=dict(cost=stats([x["j"]-y["j"] for x,y in zip(a,base)],boot),
                        success=stats([y["failed"]-x["failed"] for x,y in zip(a,base)],boot),
                        changed=sum(x["actions"]!=y["actions"] for x,y in zip(a,base)))
        b.update(event_metrics(a))
        b["target_movement"]=dict(
            fixed=sum(x["final"][p["node"]]==p["oracle"] and p["wrong"]
                      for x,r in zip(a,rows) for p in r["diagnostics"][4:]),
            broken=sum(x["final"][p["node"]]!=p["oracle"] and not p["wrong"]
                       for x,r in zip(a,rows) for p in r["diagnostics"][4:]))
        out["arms"][u]=b
    out["by_root"]=root_metrics(rows,names)
    out["same_input_retry"]=retry_metrics(rows)
    out["strata"]={}
    for k in ("topology","level"):
        for z in sorted({r[k] for r in rows}):
            group=[r for r in rows if r[k]==z]
            out["strata"][str(z)]=[len(group),*[sum(1-x["arms"][u]["failed"] for x in group) for u in names]]
    points=[p for r in rows for p in r["diagnostics"]]
    valid=[p for p in points if p["valid_input"]]
    edges=[p for p in valid if p["node"]!="D0"]
    kids=[p for p in edges if p["exposed"]]
    non=[p for p in edges if not p["exposed"]]
    pure=[p for p in kids if p["wrong"] and not p["local_wrong"]]
    def tally(t):
        return [len(t),sum(p["wrong"] for p in t),sum(p.get("intervened")==p["oracle"] for p in t),
                sum(p["verify"]=="pass" and p["wrong"] for p in t)]
    out.update(nodes=len(points),valid=len(valid),wrong=sum(x["wrong"] for x in points),
               local=confusion(valid,"local_wrong"),global_matrix=confusion(points,"wrong"),
               parents_wrong=tally(kids),parents_ok=tally(non),pure=tally(pure),
               incidentally_correct=sum(not p["wrong"] and p["local_wrong"] for p in kids),
               mixed=sum(p["wrong"] and p["local_wrong"] for p in kids),
               root_wrong=sum(x["wrong"] for x in points if x["node"]=="D0"))
    # The intervention replaces only the parent input. Count all exposed
    # child outcomes, preserving the original task as the sampling unit.
    diff=[]
    for r in rows:
        exposed=[p for p in r["diagnostics"] if p["valid_input"] and p["exposed"]]
        diff.append(sum(int(p["intervened"]==p["oracle"])-int(not p["wrong"]) for p in exposed))
    out["intervention"]=dict(corrected=sum(p["wrong"] and p["intervened"]==p["oracle"] for p in kids),
                             broken=sum(not p["wrong"] and p["intervened"]!=p["oracle"] for p in kids),
                             per_task=stats(diff,boot))
    out["by_layer"]={}
    for label,idx in (("root",[0]),("middle",[1,2,3]),("terminal",[4,5,6])):
        sub=[r["diagnostics"][i] for r in rows for i in idx]
        out["by_layer"][label]=dict(n=len(sub),wrong=sum(p["wrong"] for p in sub),
            local=confusion([p for p in sub if p["valid_input"]],"local_wrong"),
            pure=sum(p["wrong"] and not p["local_wrong"] and p["exposed"] for p in sub))
    out["examples"]={}
    for r in rows:
        for v in r["diagnostics"]:
            desc=dict(ep=r["episode"],**v,expr=r["calls"][int(v["node"][1:])]["prompt"].split("Expression: ")[1].split(".")[0])
            if v["exposed"] and v["wrong"] and not v["local_wrong"] and v["verify"]=="pass":
                out["examples"].setdefault("pure_pass",desc)
            if not v["local_wrong"] and v["verify"]=="fail":
                out["examples"].setdefault("false_alarm",desc)
    calls=[x for r in rows for x in r["calls"]]
    out["time"]={k:sum(r[k] for r in rows) for k in ("seconds","online_s","online_calls")}
    out["time"].update(startup=m["startup_s"],elapsed=m["elapsed_s"],
                      initial_tokens=sum(r["initial"]["input"]+r["initial"]["output"] for r in rows),
                      logical_online=sum(b["calls"] for b in out["arms"].values())+7*n,
                      online_tokens=sum(x["input"]+x["output"] for r in rows for x in r["calls"][:r["online_calls"]]),
                      p95=np.quantile([r["seconds"] for r in rows],.95),
                      median=np.median([r["seconds"] for r in rows]),calls=len(calls),
                      invalid=sum(x["invalid"] for x in calls),
                      tokens=sum(x["input"]+x["output"] for x in calls),
                      model_s=sum(x["model_s"] for x in calls),ipc_s=sum(x["seconds"] for x in calls),
                      call_p95=np.quantile([x["seconds"] for x in calls],.95))
    return out


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Validation requires Python assertions enabled")
    print(json.dumps(results(*load(Path(sys.argv[1]))),allow_nan=False))
