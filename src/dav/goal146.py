"""Veto a regressing proposal with a partial order, never read the suffix."""
from .goal142 import trigger
from .goal144 import blind
from .goal_tasks import top,prompt


def fuse(rows,candidates):
    prefixes={r[0]:r[4][:2] for r in top(rows)}
    proposed=[v for v in candidates if v in prefixes]
    return min(proposed,key=prefixes.get) if proposed else candidates[0]


def resolve(rows,ask,old):
    val=ask("a",prompt(rows,"a"))
    best=top(rows)
    if len(best)>1 or val!=best[0][0]:
        return fuse(rows,[blind(rows,ask),val,old])
    return val
