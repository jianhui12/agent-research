"""Judgment is downstream of all policies. Recreate the directory independently."""
from collections import defaultdict
import numpy as np
from .goal_tool import query
from .impact_eval import upper,compare


def truth(t):
    out=[]
    for i in list(range(t["w"]+1))+t["leaves"]:
        ps=[out[p] for p in t["parents"][i-t["w"]]] if i>t["w"] else []
        items=query(t["case"],t["tier"],i,ps)
        ok=(r for r in items if r[1]=="E" and r[2]=="open")
        out.append(min(ok,key=lambda r:(("gold","red","blue").index(r[3]),r[4]))[0])
    return out


def score(t,old,a):
    ref=truth(t)
    w=t["w"]
    def wrong(values):
        return [i for i in t["leaves"] if values[i-w]!=ref[i-w] or
            any(values[p]!=ref[p] for p in t["parents"][i-w])]
    initial=wrong(old)
    for v in a.values():
        bad=wrong(v["final"])
        errors=len(bad)
        v.update(bad=bad,errors=errors,damage=len(set(bad)-set(initial)),success=int(not bad),
            saved=int(not bad and bool(initial)),lost=int(not initial and bool(bad)),
            weighted=sum(t["weight"][i-2*w-1] for i in bad),j=20*errors+.25*v["calls"],
            up=int(not bad and old[:w+1]!=ref[:w+1]),hard=int(not bad and t["tier"]=="hard"))
    return ref,initial


def summary(entries):
    count=len(entries)
    out={k:sum(z[k] for z in entries) for k in ("success","hard","saved","lost","errors","damage",
        "weighted","calls","w","q","tokens","tools","invalid","writes","up","live")}
    for k in ("seconds","j","tool_s","service","model_s","graph_s"):
        out[k]=sum(z[k] for z in entries)/count
    out["p95"]=float(np.quantile([v["seconds"] for v in entries],.95))
    out["failure_rate"]=1-out["success"]/count
    return out


def summarize(rows,names,target,base,variants):
    strata=defaultdict(list)
    for j,r in enumerate(rows):
        t=r["t"]
        strata[t["n"],t["tier"],t["mode"]].append(j)
    rng=np.random.default_rng(14231)
    ix=np.concatenate([rng.choice(g,(10000,len(g))) for g in strata.values()],axis=1)
    series={k:[r["arms"][k] for r in rows] for k in names}
    arms={k:summary(u) for k,u in series.items()}
    def match(k,b):
        c=compare(series[k],series[b],ix)
        intact=(arms[k]["damage"]<=arms[b]["damage"] and
                  not any(u["lost"]>v["lost"] for u,v in zip(series[k],series[b])))
        c["pass_dev"]=bool(c["success"][1]>0 and c["success"][5]==0 and intact)
        c["active"]=bool(c["success"][1]>0 and arms[k]["saved"]>arms[b]["saved"] and intact)
        c["intact"]=intact
        return c
    paired={k:match(target,k) for k in names if k!=target}
    versus={k:match(k,"all"+k[1:]) for k in variants}
    prior={k:match(k,"v141") for k in variants}
    return dict(n=len(rows),initial=sum(not r["old_bad"] for r in rows),
        initial_errors=sum(len(r["old_bad"]) for r in rows),goals=sum(r["t"]["w"] for r in rows),
        arms=arms,paired=paired,versus=versus,prior=prior)
