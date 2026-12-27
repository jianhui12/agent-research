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


def annotate(records,root):
    wanted={r["id"]:r for r in records}
    for phase,rows in split_inputs(Path(root)).items():
        if phase not in ("cal","d1","d2","d3"):
            continue
        for d,_,r in rows:
            tid=d+"-"+str(r["task_id"])
            if tid in wanted:
                _,plan=prepare(d,r["task_id"],r["traj"])
                wanted[tid]["links"]=links(plan)
    if not all("links" in r for r in records):
        raise ValueError("missing transaction structure")
