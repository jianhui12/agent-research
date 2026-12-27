"""Blind the second view to the original identifier, band and proposal."""
from .goal142 import trigger
from .goal_tasks import top,prompt


def blind(rows,ask):
    pool=top(rows)[::-1]
    view="\n".join(f"{j+1} {row[4]}" for j,row in enumerate(pool))
    text=("Select the alphabetically first tag from this shortlist. Compare letters A to Z "
          "from left to right. Return its position as JSON integer result.\n"+view+"\n/no_think")
    j=ask("blind",text)
    return pool[j-1][0] if j is not None and 1<=j<=len(pool) else None


def resolve(rows,ask,old):
    val=ask("a",prompt(rows,"a"))
    if val not in [r[0] for r in top(rows)]:
        return blind(rows,ask)
    return val
