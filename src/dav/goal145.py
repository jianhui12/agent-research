"""Check every ambiguous top band on already selected or rebound nodes."""
from .goal142 import trigger
from .goal144 import blind
from .goal_tasks import top,prompt


def resolve(rows,ask,old):
    val=ask("a",prompt(rows,"a"))
    best=top(rows)
    if len(best)>1 or val!=best[0][0]:
        return blind(rows,ask)
    return val
