"""User-separated, balanced retail sample. No reference fields are passed to the model."""
from collections import defaultdict
from hashlib import sha256
import json

from .live_env import load,splits as old_splits
from .tau_tasks import WRITES,seed,writes

SEED=11117


def group(uid):
    return sha256(str(("retail",uid)).encode()).hexdigest()[:16]


def splits(root):
    used={x["group"] for rows in old_splits(root).values() for x in rows}
    ts=load(root)
    for key in ("retail/dev","retail/test"):
        used.update(group(t.user_id) for t in ts[key])
    old=json.loads((root/"historical_trajectories/gpt-4o-retail.json").read_text())
    used.update(group(r["info"]["task"]["user_id"]) for r in old if writes(r["traj"]))
    grouped=defaultdict(list)
    tasks=ts["retail/train"]
    for i,t in enumerate(tasks):
        user=group(t.user_id)
        if user not in used:
            grouped[user].append(i)
    strata=defaultdict(list)
    for g,indices in grouped.items():
        i=min(indices,key=lambda j:seed(SEED,"task",j))
        label=next((a.name.split("_")[0] for a in tasks[i].actions if a.name in WRITES),None)
        if label:
            strata[label].append(dict(domain="retail",split="train",index=i,
                                      id=f"retail/train/{i}",group=g))
    bins=[sorted(strata[k],key=lambda obj:seed(SEED,"user",obj["group"]))
          for k in ("cancel","return","exchange","modify")]
    assert min(map(len,bins))>=10
    def balanced(i,j):
        return [row for z in range(i,j) for row in
                sorted((b[z] for b in bins),key=lambda x:seed(SEED,"rank",x["id"]))]
    out=dict(hold=balanced(0,5),dev=balanced(5,9),smoke=balanced(9,10)[:2])
    users=[x["group"] for cases in out.values() for x in cases]
    assert len(set(users))==len(users)==38 and not used.intersection(users)
    return out
