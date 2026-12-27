"""Observable equivalence classes of candidate arguments. No reference labels."""
from collections import defaultdict
import json
from pathlib import Path

from .tau_tasks import prepare,split_inputs


def links(plan):
    groups=defaultdict(list)
    for _,_,i,options,_ in plan:
        if i is None:
            continue
        for field in sorted(options[0]):
            values=[json.dumps(t[field],sort_keys=True) for t in options]
            domain=sorted(set(values))
            if len(domain)>1:
                groups[field,tuple(domain)].append((i,[domain.index(v) for v in values]))
    return [group for group in groups.values() if len(group)>1]


def support(plan,slots):
    out={}
    for _,_,i,options,_ in plan:
        if i is None:
            continue
        text=" ".join(line[6:] for line in slots[i]["prompt"].splitlines()
                      if line.startswith("user: ")).casefold()
        fields=[k for k in options[0] if any(t[k]!=options[0][k] for t in options)]
        out[i]=[sum(isinstance(t[k],str) and len(t[k].strip())>=3 and t[k].casefold() in text
                    for k in fields) for t in options]
    return out


def scope(plan):
    from collections import Counter
    out={}
    for _,_,i,options,_ in plan:
        if i is None or "item_ids" not in options[0]:
            continue
        bags=[Counter(t["item_ids"]) for t in options]
        out[i]=[[a<=b for b in bags] for a in bags]
    return out


def annotate(records,root):
    wanted={r["id"]:r for r in records}
    for phase,rows in split_inputs(Path(root)).items():
        if phase not in ("cal","d1","d2","d3"):
            continue
        for d,_,r in rows:
            tid=d+"-"+str(r["task_id"])
            if tid in wanted:
                slots,plan=prepare(d,r["task_id"],r["traj"])
                wanted[tid]["links"]=links(plan)
                wanted[tid]["scope"]=scope(plan)
                wanted[tid]["support"]=support(plan,slots)
    if not all("links" in r for r in records):
        raise ValueError("missing transaction structure")
