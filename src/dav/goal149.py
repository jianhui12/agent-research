"""Change the representation of ambiguous suffixes, never compute their minimum."""
from .goal147 import trigger
from .goal146 import fuse
from .goal148 import shortlist,review
from .goal_tasks import top,prompt


def suffix(row):
    return int("".join(f"{ord(ch)-64:02}" for ch in row[4][2:]))


def verify(pool,ask):
    if len(pool)==1:
        return review(pool,ask)
    codes={suffix(r):r[0] for r in pool[::-1]}
    assert len(codes)==len(pool) and len({len(r[4]) for r in pool})==1
    text=("Which integer has the smallest numerical value? "+", ".join(map(str,codes))
          +". Return the smallest number itself (not its index) as JSON integer result. /no_think")
    return codes.get(ask("code",text))


def resolve(rows,ask,old):
    val=ask("a",prompt(rows,"a"))
    best=top(rows)
    if len(best)>1 or val!=best[0][0]:
        return fuse(rows,[verify(shortlist(rows),ask),val,old])
    return val
