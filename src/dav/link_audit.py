"""本地已完成面板的复算。每行均按其实际 split 取参考，不向控制器回传。"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

from .intent_audit import counts
from .intent_chain import empty_reward, trajectory
from .intent_replay import score_replay
from .link_sample import NAMES, ARMS, study
from . import link_follow
from .link_events import events, pair
from .live_env import load
from .live_run import paired
from .open_audit import compare, detail
from .open_path import path as diagnosis, exact_p
from .op_policy import WRITES, lookup
from .suffix_audit import require
from .suffix_report import report
from .tx_audit import replay
from .tx_sample import SEED


def catalog_key(r):
    k = r["domain"]+"/"+r["split"]
    require(r["id"]==k+"/"+str(r["index"]) and k in ("retail/train","retail/dev","retail/pre41","retail/rev41","retail/pre42","retail/pre43"))
    return k


def reference(cat, r):
    task=cat[catalog_key(r)][r["index"]]
    a, = [a for a in task.actions if a.name in WRITES]
    return dict(name=a.name,kwargs=a.kwargs)


def brief(row):
    return {k:v for k,v in row.items() if v}


def differences(y,baseline,w):
    a,b,c,*interval=paired(y,baseline,w)
    return dict(wtl=[a,b,c],delta_pp=interval,p=exact_p(a,c))


def timing(rows,main,cat):
    results, pairs, stages = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    for r in rows:
        ref = reference(cat,r)
        for arm in main:
            e=r["arms"][arm]
            z=events(e,ref)
            t=e["trace"]
            z["preference"]=sum(x["kind"]=="preference_before_issue" for x in t)
            z["window"]=sum(x["kind"]=="out_of_window" for x in t)
            z["dispatch"]=sum(x["kind"]=="dispatch" for x in t)
            z["expired"]=sum(x["kind"]=="release_expired" for x in t)
            z["invalid_dispatch"]=sum(x["kind"]=="invalid_dispatch" for x in t)
            z["steps_exhausted"]=int(e["reason"]=="steps")
            z["found"]=int(ref["kwargs"].get("order_id") in lookup(e["hist"])[2])
            z["early"]=sum(x["kind"]=="early_intake" for x in t)
            questions=Counter(a["kwargs"]["content"] for role,a in e["hist"]
                              if role=="agent" and a["name"]=="respond" and "?" in a["kwargs"]["content"])
            z["repeated"]=int(any(n>1 for n in questions.values()))
            z["excess_question"]=sum(n-1 for n in questions.values())
            if arm.endswith(("41","42","43")):
                z["joint_updates"]=sum(x["kind"]=="joint_update" for x in t)
                for mode in ("verify","pending","revised","status"):
                    z["mode_"+mode]=sum(x["kind"] in ("disclose","redisclose") and
                                        x.get("form","").removeprefix("verb_")==mode and x["index"]<len(e["hist"]) for x in t)
                require(z["after_stop"]==z["unlinked_writes"]==0)
            if arm.endswith(("41","42","43")) or arm in {"v40","late40","long40","freeze40","v39","brief39","full39","now39","freeze39"}:
                require(z["dispatch"]>=z["writes"])
                for j,(role,a) in enumerate(e["hist"]):
                    if role!="agent" or a["name"] not in WRITES:
                        continue
                    msg, = [x for x in t if x["kind"]=="dispatch" and x["index"]==j]
                    issued, = [x for x in t if x["kind"] in ("disclose","redisclose") and x["index"]==j-2]
                    require(msg["issued"]==j-2 and msg["version"]==issued["version"])
            results[arm].update(z)
            if arm in ("v38","v39","v40","v43","v42","bind42","v41","joint41","confirm41"):
                for k,v in diagnosis(e,ref)["stage"].items():
                    stages[arm][ref["name"].split("_")[0]+"/"+k]+=v
        for a,b in [("v42","bind42"),("v41","joint41"),("confirm41","v40"),("v41","freeze41"),("v39","v38"),("form39","v38"),("v39","brief39"),
                    ("v39","full39"),("v39","now39"),("v39","freeze39"),
                    ("v40","v38"),("v40","v39"),("v40","long40"),("v40","late40"),("v40","freeze40")]:
            if a not in main or b not in main:
                continue
            pairs[a+"_vs_"+b].update(pair(r["arms"][a],r["arms"][b],ref))
    return dict(events={k:brief(c) for k,c in results.items()},
                copy_pairs={k:brief(c) for k,c in pairs.items()},stages=stages)


def collect(name):
    root = Path("results/external_tau_59a200c")
    p = Path("results/dav_live_"+name)
    follow = name=="lk40"
    if name=="pre43":
        from . import pre_final
        panels=pre_final.study(root,name)
        expected=pre_final.ARMS
    elif name=="pre42":
        from . import pre_next
        panels=pre_next.study(root,name)
        expected=pre_next.ARMS
    elif name=="rev41":
        from . import pre_study, pre_revision
        panels=pre_study.revision(root,name)
        expected=pre_study.REV_ARMS
    elif name=="pre41":
        from . import pre_study, pre_panel
        panels = pre_study.study(root,name)
        expected = pre_study.ARMS
    else:
        panels = (link_follow.study if follow else study)(root,name)
        expected = link_follow.ARMS if follow else ARMS
    s = report(p,panels["dev"])
    rows,arms,ledger = replay(p,"dev",panels)
    require(len(rows)==len(panels["dev"])==s["n"] and arms==expected)
    require(ledger["sha256"]==s["sha256"] and ledger["sha"]==s["commit"])
    manifest = json.loads((p/"manifest.json").read_text())
    closed = json.loads(p.with_name(p.name+"_pool").joinpath("closed.json").read_text())
    require(manifest["pid"]==ledger["pid"] and manifest["study"]==name)
    s.update(pid=manifest["pid"],study=name,models=manifest["models"],gpu_seconds=closed["gpu_seconds"])
    cat = load(root)
    if name=="pre43":
        split = "retail/pre43"
        cat[split] = pre_final.tasks(root)
        require(manifest["pre43"]==pre_final.summary(root))
        s["panel"] = manifest["pre43"]
    elif name=="pre42":
        split = "retail/pre42"
        cat[split] = pre_next.tasks(root)
        require(manifest["pre42"]==pre_next.summary(root))
        s["panel"] = manifest["pre42"]
    elif name=="rev41":
        split = "retail/rev41"
        cat[split] = pre_revision.tasks(root)
        require(manifest["rev41"]==json.loads(json.dumps(pre_revision.summary(root))))
        s["panel"] = manifest["rev41"]
    elif name=="pre41":
        split = "retail/pre41"
        cat[split] = pre_panel.tasks(root)
        require(manifest["pre41"]==pre_panel.summary(root))
        s["panel"] = manifest["pre41"]
    else:
        split = "retail/"+("train" if follow else NAMES[name])
    require(all(catalog_key(r)==split for r in rows))
    main = [a for a in arms if not a.startswith(("clone_", "fresh_"))]
    by = {k:defaultdict(Counter) for k in main}
    strata, pairs, repeat = defaultdict(Counter),defaultdict(Counter),Counter()
    y = defaultdict(list)
    for r in rows:
        ref=reference(cat,r)
        kind = ref["name"].split("_")[0]
        tags = [kind,"several" if len(ref["kwargs"].get("item_ids",[]))>1 else "other"]
        for k in tags:
            strata[k]["n"]+=1
        d = {}
        for arm,e in r["arms"].items():
            if arm not in by:
                a=counts(e,[ref],True)
                repeat.update({k:a[k] for k in ("ticket_fail","ticket_ok","writes")})
                continue
            d[arm]=detail(e,[ref],arm!="plain")
            for label,v in d[arm].items():
                by[arm][label].update(v)
            y[arm].append(d[arm]["chain"]["strict"])
            for k in tags:
                strata[k][arm]+=e["y"]
                strata[k][arm+"_strict"]+=y[arm][-1]
                strata[k][arm+"_covered"]+=d[arm]["all"]["covered"]
        for arm in main[:-1]:
            pairs[arm].update(compare(r["arms"][main[-1]],r["arms"][arm],d[main[-1]],d[arm]))
    n=len(rows)
    w=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=5000)/n
    contrasts={arm:differences(y[main[-1]],y[arm],w) for arm in main[:-1]}
    for arm,z in by.items():
        require(sum(z["loss"].values())==n and z["cost"]["extra"]==s["arms"][arm]["extra"])
        require(all(z["all"][k]==s["arms"][arm][k] for k in ("ok","writes")))
        require(all([x in (0,1) for x in y[arm]]))
    s["audit"]["repeated"]=repeat
    s.update(details=by,strata=strata,paired=pairs,strict_pairs=contrasts)
    scores = score_replay(rows,cat[split],main)
    empty=Counter()
    for r in rows:
        neutral,unchanged=empty_reward(r)
        empty.update(n=1,reward=neutral,unchanged=unchanged)
        for a in main:
            empty[a+"_ok_empty"]+=neutral*r["arms"][a]["y"]
    require(all(scores[k]["score"]==s["arms"][k]["ok"] for k in main))
    flow=timing(rows,main,cat)
    return dict(metrics=s,replay=dict(ledger=ledger,scores=scores,empty=empty),flow=flow)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("name",choices=tuple(NAMES)+("lk40","pre41","rev41","pre42","pre43"))
    require(__debug__)
    print(json.dumps(collect(parser.parse_args().name),separators=(",",":"),allow_nan=False))
