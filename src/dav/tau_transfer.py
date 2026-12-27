"""New actor and heterogeneous reviewers. Reuse only blind replies with identical inputs."""
import json
from pathlib import Path
import os
from time import perf_counter

from .tau_tasks import PIN, Sandbox, split_inputs, prepare, actions, reference, grade
from .tau_worker import worker, P, M, G, Q
from .tau_bank import draw, dump, public, key, base, revision, options, alternatives
from .tau_links import links
from .tau_replay import load_bank
from .tau_policy import apply


def reachable(row,plan):
    # Two matching reviews may license an unqueried member in a shared field class.
    v=row["v"]
    yield from alternatives(v,row["reviews"],row["k"])
    for group in links(plan):
        for t in sorted(set(group[0][1])):
            change={j:vals.index(t) for j,vals in group if vals[v[j]]!=t}
            if len(change)<=row["k"]:
                yield apply(v,change)


def episode(w,box,d,g,r,phase,old):
    tid=d+"-"+str(r["task_id"])
    slots,plan=prepare(d,r["task_id"],r["traj"])
    cached=old[tid]
    assert public(slots)==cached["x"] and g==cached["group"] and phase==cached["phase"]
    def ask(role,model):
        return [draw(w,slots,tid,role,i,model) for i in range(len(slots))]
    row=base(slots,tid,g,d,phase,plan,ask("draft",P))
    row["reviews"]={"other":cached["reviews"]["other"],"qwen":cached["reviews"]["same"],
                    "mistral":ask("mistral",M),"same":ask("same",P)}
    assert all(z["model"]==G for z in row["reviews"]["other"])
    assert all(z["model"]==Q for z in row["reviews"]["qwen"])
    oracle=reference(box,d,r)
    def run(v):
        return grade(box.execute(d,actions(plan,v)),oracle)
    row["archive"]=run(None)
    row["ref_errors"]=oracle[2]
    row["mismatch"]=int(row["archive"]["y"]!=r["reward"])
    row["scores"]={}
    for v in reachable(row,plan):
        if key(v) not in row["scores"]:
            row["scores"][key(v)]=run(v)
    return row


def main():
    p=options()
    p.add_argument("--extra",type=Path,required=True)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--part",choices=["smoke","dev"],required=True)
    a=p.parse_args()
    a.only_new=True
    if a.part=="dev":
        prev,h=load_bank(a.previous)
    else:
        from hashlib import sha256
        data=(a.previous/"bank.jsonl").read_bytes()
        h=sha256(data).hexdigest()
        prev=[json.loads(q) for q in data.splitlines()]
    old={r["id"]:r for r in prev}
    bins=split_inputs(a.root)
    todo=[(d,g,r,p) for p in (["smoke"] if a.part=="smoke" else ["cal","d1","d2","d3"])
          for d,g,r in bins[p]]
    assert len(todo)==len(old)
    box=Sandbox(a.root)
    a.out.mkdir()
    t=perf_counter()
    m=dict(commit=revision(),pid=os.getpid(),source=PIN,seed=15219,part=a.part,previous=h,
           image=a.image,gpu=a.gpu,total=len(todo),done=0)
    dump(a.out/"manifest.json",m)
    calls=invalid=cached=bad=errors=0
    with worker(a,m) as w,(a.out/"bank.jsonl").open("x") as f:
        for d,g,r,phase in todo:
            row=episode(w,box,d,g,r,phase,old)
            bad+=row["mismatch"]
            errors+=len(row["ref_errors"])
            for rr in [row["draft"],row["reviews"]["same"],row["reviews"]["mistral"]]:
                invalid+=sum(z["value"] is None for z in rr)
                calls+=len(rr)
            cached+=2*len(row["x"])
            print(json.dumps(row),file=f,flush=True)
            m["done"]+=1
            dump(a.out/"manifest.json",m)
            print(phase,m["done"],round(perf_counter()-t,2),calls,invalid,bad)
    m["wall"]=perf_counter()-t
    dump(a.out/"manifest.json",m)
    dump(a.out/"summary.json",dict(done=m["done"],calls=calls,cached=cached,invalid=invalid,
         archive_mismatch=bad,ref_errors=errors,wall=m["wall"]))


if __name__=="__main__":
    main()
