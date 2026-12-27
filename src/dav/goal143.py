"""Challenge a dominated proposal even when it passes the eligibility test."""
from .goal142 import trigger
from .goal_tasks import top,prompt


def resolve(rows,ask,old):
    val=ask("a",prompt(rows,"a"))
    if val not in [r[0] for r in top(rows)]:
        val=ask("check",prompt(rows[::-1],"check"))
    return val
