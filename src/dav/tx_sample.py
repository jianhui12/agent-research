"""New customers, one task each. The controller never sees strata."""
from collections import defaultdict
import json
from .op_sample import splits as recent,old_splits,group,load,WRITES,seed,writes

SEED=11207


def splits(root):
    used={x["group"] for f in (recent,old_splits) for rows in f(root).values() for x in rows}
    ts=load(root)
    for k in ("retail/dev","retail/test"):
        used.update(group(t.user_id) for t in ts[k])
    old=json.loads((root/"historical_trajectories/gpt-4o-retail.json").read_text())
    used.update(group(r["info"]["task"]["user_id"]) for r in old if writes(r["traj"]))
    g=defaultdict(lambda:defaultdict(list))
    for i,t in enumerate(ts["retail/train"]):
        uid=group(t.user_id)
        steps=[a.name.split("_")[0] for a in t.actions if a.name in WRITES]
        if steps and uid not in used:
            g["multi" if len(steps)>1 else steps[0]][uid].append(i)
    bins=[[] for _ in range(11)]
    for key in ("multi","modify","cancel","return","exchange"):
        size=2 if key=="multi" else 1
        users=sorted(set(g[key])-used,key=lambda u:seed(SEED,key,u))
        assert len(users)>=size*11
        for j,u in enumerate(users[:size*11]):
            used.add(u)
            i=min(g[key][u],key=lambda x:seed(SEED,"task",x))
            bins[j//size].append(dict(domain="retail",split="train",index=i,
                                     id=f"retail/train/{i}",group=u))
    panel=[t for b in bins for t in sorted(b,key=lambda x:seed(SEED,"order",x["id"]))]
    assert len(set(t["group"] for t in panel))==66
    return dict(hold=panel[:36],dev=panel[36:60],smoke=panel[60:])
