"""Screen candidates by partial dominance before the anonymous review."""
from .goal147 import trigger
from .goal146 import fuse
from .goal144 import blind as review
from .goal_tasks import top,prompt


def shortlist(rows):
    best=top(rows)
    prefix=min(r[4][:2] for r in best)
    return [r for r in best if r[4][:2]==prefix]


def resolve(rows,ask,old):
    val=ask("a",prompt(rows,"a"))
    best=top(rows)
    if len(best)>1 or val!=best[0][0]:
        return fuse(rows,[review(shortlist(rows),ask),val,old])
    return val
