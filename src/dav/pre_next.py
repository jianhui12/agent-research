"""独立的顺序验证，前两批不得再入选。"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from . import pre_panel, pre_revision
from .op_sample import group
from .pre_study import revision, study as primary, PANEL_SEED

SEED=11421
ARMS="plain v41 bind42 clone_v42 v42".split()


def take(candidates):
    counts=Counter()
    result=[]
    for entry in candidates:
        _,kind,kw,_=entry
        level=(kind,len(kw.get("item_ids",[])))
        if counts[level] < (4 if kind=="cancel" else 2):
            counts[level]+=1
            result.append(entry)
    if len(result)!=16 or len(set(x[0] for x in result))!=16 or set(counts)!=set(pre_panel.DESIGN):
        raise ValueError("unbalanced follow-up")
    return result


@lru_cache(maxsize=2)
def _panel(root, batch_seed=SEED):
    data,excluded=pre_panel._source(root)
    blocked=set(excluded)
    for module in (pre_panel,pre_revision):
        blocked.update(t.user_id for t in module.tasks(root))
    if batch_seed==11431:
        blocked.update(t.user_id for t in _panel(root)[0])
    elif batch_seed!=SEED:
        raise ValueError("unknown follow-up")
    selected=take(pre_panel._select(data,blocked,batch_seed))
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.types import Task,Action
    tools={tool.get_info()["function"]["name"]:tool for tool in ALL_TOOLS}
    result=[]
    for uid,kind,kw,instruction in selected:
        a=Action(name=pre_panel.TOOLS[kind],kwargs=deepcopy(kw))
        trial=deepcopy(data)
        receipt=tools[a.name].invoke(data=trial,**deepcopy(kw))
        if (str(receipt).startswith("Error") or trial==data or uid in blocked or
                trial["orders"][kw["order_id"]]["status"]!=pre_panel.STATUS[kind]):
            raise ValueError("unverified task")
        result.append(Task(user_id=uid,actions=[a],instruction=instruction,outputs=[]))
    payload=[[t.user_id,t.instruction,t.actions[0].name,t.actions[0].kwargs,t.outputs] for t in result]
    digest=sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return result,dict(n=len(result),seed=batch_seed,base=pre_panel.SEED,sha256=digest,
                       available_before_selection=len(set(data["users"])-blocked),overlap=0,
                       strata=Counter(f"{a.name}/{len(a.kwargs.get('item_ids',[]))}"
                                      for t in result for a in t.actions))


def tasks(root):
    return deepcopy(_panel(Path(root).resolve())[0])


def summary(root):
    return deepcopy(_panel(Path(root).resolve())[1])


def study(root,name):
    if name!="pre42":
        raise ValueError(name)
    p=primary(root,"pre41")
    r=revision(root,"rev41")
    dev=[dict(domain="retail",split="pre42",index=i,id=f"retail/pre42/{i}",group=group(t.user_id))
         for i,t in enumerate(tasks(root))]
    if len({x["group"] for x in dev+p["dev"]+r["dev"]+p["smoke"]})!=53:
        raise ValueError("overlap")
    return dict(smoke=p["smoke"],dev=dev)


if __name__=="__main__":
    print(json.dumps(summary(Path("results/external_tau_59a200c")),sort_keys=True))
