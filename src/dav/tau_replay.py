"""Measured-call replay. Wall-clock confirmation uses the same policy interface."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json
import os

from .tau_policy import observe, Calibration, make_policy
from .tau_bank import key, dump, revision
from .tau_metric import stats


def result(z,v,base,seconds=0.,used=0,late=0,prefix=None,events=None):
    return dict(y=z["y"],db=z["db"],errors=len(z["errors"]),s=seconds,used=used,late=late,
                changed=int(v!=base),prefix=prefix or [z["y"]],events=events or [])


def controls(r):
    v=r["v"]
    z=r["scores"][key(v)]
    return {"draft":dict(result(z,v,v),setup=sum(a["cost"] for a in r["draft"])+z["cost"]),
            "archive":result(r["archive"],v,v,r["archive"]["cost"])}


def replay(cal,r,arm):
    t=perf_counter()
    o=observe(r)
    pol=make_policy(cal,arm,o)
    budget=cal.deadline*o["k"]
    v=r["v"]
    z=r["scores"][key(v)]
    fees=0.
    prefix=[z["y"]]
    trace=[]
    late=0
    for _ in range(o["k"]):
        left=budget-(perf_counter()-t+fees)
        if left<=0:
            break
        request=pol.query(left)
        if request is None:
            break
        i,a=request
        call=r["reviews"][a][i]
        fees+=call["cost"]
        u=pol.commit(i,call["value"])
        candidate=r["scores"][key(u)]
        if v!=u:
            fees+=candidate["cost"]
        elapsed=perf_counter()-t+fees
        trace.append([i,a,call["value"],u,elapsed])
        if elapsed>budget:
            late=1
            break
        z,v=candidate,u
        prefix.append(z["y"])
    return result(z,v,r["v"],perf_counter()-t+fees,len(trace),late,prefix,trace)


def load_bank(p):
    m=json.loads((p/"manifest.json").read_text())
    assert m["total"]==m["done"] and m["seed"]==15219 and (p/"summary.json").is_file()
    buf=(p/"bank.jsonl").read_bytes()
    records=[json.loads(s) for s in buf.splitlines()]
    assert len({r["id"] for r in records})==m["done"]
    from .tau_links import annotate
    annotate(records,p.parent/"external_tau_59a200c")
    return records,sha256(buf).hexdigest()


def main():
    p=ArgumentParser()
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--level",type=int,choices=(1,2,3),required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    records,h=load_bank(a.bank)
    cal=Calibration([r for r in records if r["phase"]=="cal"])
    tasks=[r for r in records if r["phase"] in ["d1","d2","d3"][:a.level]]
    assert not set(r["group"] for r in tasks)&set(r["group"] for r in cal.rows)
    if a.smoke:
        tasks=tasks[:2]
    arms=["draft","archive",*a.arms]
    assert len(set(arms))==len(arms)
    rows=[]
    for r in tasks:
        out=controls(r)
        for arm in a.arms:
            out[arm]=replay(cal,r,arm)
        rows.append(dict(id=r["id"],group=r["group"],domain=r["domain"],arms=out))
    report=stats(rows,arms)
    if a.smoke:
        print("smoke",len(rows),arms)
        return
    a.out.mkdir()
    dump(a.out/"manifest.json",dict(part="replay",commit=revision(),pid=os.getpid(),
         seed=15219,level=a.level,bank=str(a.bank),sha256=h,deadline=cal.deadline,
         total=len(tasks),done=len(rows),arms=arms))
    dump(a.out/"panel.json",rows)
    dump(a.out/"summary.json",report)
    print("ok",len(rows),arms[-1],report["arms"][arms[-1]],report["vs"])


if __name__=="__main__":
    main()
