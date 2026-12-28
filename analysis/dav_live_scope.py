"""Analysis only, no model or environment calls. Run after completing d0..d9 and h11."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from dav.live_env import load, SEED
from dav.live_run import approval_flag, summarize
from dav.live_budget import compute
from dav.tau_tasks import PIN, WRITES, seed

BASE=Path("results")


def records(name,expected,catalog):
    inflated=peak=raw_peak=0
    d=BASE/("dav_live_"+name)
    raw=(d/"panel.jsonl").read_bytes()
    rows=list(map(json.loads,raw.splitlines()))
    m=json.loads((d/"manifest.json").read_text())
    s=json.loads((d/"summary.json").read_text())
    assert len(rows)==m["done"]==m["total"]==s["n"]==expected
    assert not (d/"errors.jsonl").read_bytes()
    assert m["source"]==PIN and m["seed"]==SEED
    assert (m["deadline"],m["k"],m["steps"])==(75,2,18)
    job=d.with_suffix(".job").read_text()
    log=d.with_suffix(".log").read_text()
    assert m["commit"] in job and f'PID={m["pid"]}' in job
    assert "Traceback" not in log and log.splitlines()[-1].startswith(f"DONE {expected} ")
    assert "passed" in d.with_suffix(".tests.log").read_text()
    if name!="d0":
        assert "DONE 1 " in d.with_suffix(".smoke.log").read_text()
    assert s==summarize(rows,m["arms"])
    for q,r in zip(m["tasks"],rows):
        assert all(q[k]==r[k] for k in q)
        assert sorted(r["arms"])==sorted(m["arms"])==sorted(r["order"])
        for a,e in r["arms"].items():
            calls=Counter()
            for u in e["calls"]:
                role=u["role"]
                assert u["seed"]==seed(SEED,r["id"],role,calls[role])
                assert u["model"] in m["models"]
                assert name!="h11" or not u["cached"]
                calls[role]+=1
            assert e["review"]==calls["judge"]+calls["propose"]<=2
            # Env.calculate_reward() appends non-terminating reference calls via Env.step().
            actual=sum(role=="agent" for role,_ in e["hist"])
            gt=catalog[r["domain"]+"/"+r["split"]][r["index"]]
            assert 0<=actual<=18 and (not e["y"] or e["s"]<=75)
            assert 0<=e["steps"]-actual<=len(gt.actions)
            if e["reason"]=="steps":
                assert actual==e["steps"]==18
            peak=max(peak,actual)
            raw_peak=max(raw_peak,e["steps"])
            inflated+=int(e["steps"]>actual)
    return rows,dict(sha256=sha256(raw).hexdigest(),pid=m["pid"],n=len(rows),sha=m["commit"],
                     peak=peak,env_peak=raw_peak,with_scoring_steps=inflated)


def delta(rows,left,right):
    c=Counter()
    for row in rows:
        x,z=[row["arms"][a] for a in (left,right)]
        a,b=x["hist"],z["hist"]
        pair=next((j for j in range(min(len(a),len(b))) if a[j]!=b[j]),None)
        if pair is None:
            label="identical" if a==b else "shorter"
        elif a[pair][0]!="agent":
            label="observation"
        else:
            act=a[pair][1]
            if act["name"]=="respond" and "approval for the following action" in act["kwargs"]["content"]:
                # First observed divergence is an explicit request to redeem a pending action.
                exits=x["reason"]=="stop" and len(a)==pair+2 and a[-1][0]=="customer"
                label="receipt_exit" if exits else "receipt_other"
            elif act["name"]=="respond":
                label="message"
            elif act["name"] in WRITES:
                label="write"
            else:
                label="tool"
        c[label]+=1
        c[label+"_delta"]+=x["y"]-z["y"]
    assert sum(v for k,v in c.items() if k.endswith("_delta"))==sum(r["arms"][left]["y"]-r["arms"][right]["y"] for r in rows)
    return dict(c)


def diagnose(rows,arms,catalog):
    by=Counter()
    sums={a:Counter() for a in arms}
    for r in rows:
        part=r["domain"]+"/"+r["split"]
        task=catalog[part][r["index"]]
        need=any(act.name in WRITES for act in task.actions)
        by[part]+=1
        by["reference_write"]+=int(need)
        for a in arms:
            v=r["arms"][a]
            h=v["hist"]
            c=sums[a]
            c[r["domain"]+"_ok"]+=v["y"]
            c["write_goal_ok"]+=need*v["y"]
            c["other_goal_ok"]+=(not need)*v["y"]
            c["attempt_goal"]+=need*(v["writes"]>0)
            c["extra_attempt"]+=(not need)*(v["writes"]>0)
            c["unsolved_no_attempt"]+=int(need and v["writes"]==0 and not v["y"])
            c["inline_stop"]+=int(v["reason"]=="stop" and h[-1][1].strip()!="###STOP###")
            c["flagged_win"]+=int(v["y"] and v["flagged"]>0)
            c["replaced"]+=int(bool(v["event"] and v["event"]["changed"]))
            c["worked_after_change"]+=int(bool(v["y"] and v["event"] and v["event"]["changed"]))
            for j,(role,u) in enumerate(h[:-1]):
                if role!="agent" or u["name"] not in WRITES:
                    continue
                if h[j+1][0]=="tool" and not h[j+1][1].lower().startswith("error"):
                    c["accepted"]+=1
                    c["flagged_accepted"]+=int(not approval_flag(h[:j]))
            for u in v["calls"]:
                c[u["role"]]+=1
                c["fresh"]+=int(not u["cached"])
                c["reused"]+=int(u["cached"])
                c["token_limit"]+=int(u.get("end")=="length")
    return dict(groups=by,arms=sums)


def check_examples():
    from fractions import Fraction as F
    from itertools import product
    assert F(2,5)<F(9,10)*F(7,10)
    same=((0,0,0),(1,1,1),(1,1,1))
    staggered=((0,1,1),(1,0,1),(1,1,0))
    def margins(world):
        return tuple(map(sum,zip(*world)))
    def joint(world):
        return sum(map(all,world))
    assert margins(same)==margins(staggered)==(2,2,2)
    assert joint(same)==2 and joint(staggered)==0
    for world in product(tuple(product((0,1),repeat=3)),repeat=3):
        counts=margins(world)
        assert max(0,sum(counts)-6)<=joint(world)<=min(counts)


def main():
    check_examples()
    catalog=load(BASE/"external_tau_59a200c")
    report={"ledger":{}}
    for j in range(10):
        k=f"d{j}"
        rows,report["ledger"][k]=records(k,4 if j<3 else 8 if j<6 else 12,catalog)
        if j:
            assert ids==[x["group"] for x in rows][:len(ids)]
        ids=[x["group"] for x in rows]
    hold,report["ledger"]["h11"]=records("h11",16,catalog)
    assert len(set(ids+[r["group"] for r in hold]))==28
    for name,subset in [("dev",rows),("hold",hold)]:
        arms=list(subset[0]["arms"])
        report[name]=diagnose(subset,arms,catalog)
        pairs=[("v9","v8"),("v4","count"),("count","regen"),("v4","plain")]
        pairs+=[("v8","v6")] if name=="dev" else [("v4","canonical"),("canonical","plain")]
        report[name]["diff"]={a+"-"+b:delta(subset,a,b) for a,b in pairs}
    cfg=json.loads(Path("docs/live_freeze.json").read_text())
    report["budget"]=compute(hold,cfg["arms"])
    print(json.dumps(report))


if __name__=="__main__":
    main()
