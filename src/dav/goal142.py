"""Product over distinct necessary bindings, not over independent paths."""
from math import prod
from .goal_tasks import eligible,prompt


def forced(z):
    if z.alarm or z.better:
        return True
    if z.peers==1:
        return False
    if z.count==z.width:
        return True
    return None


def trigger(z,p):
    fixed=forced(z)
    if fixed is not None:
        return fixed
    gain=(.70-1/z.peers)*prod(p["rest"])
    fee=z.cost+(1-1/z.peers)*z.future_cost
    p.update(gain=gain,fee=fee)
    return gain>=.008*fee


def resolve(rows,ask,old):
    val=ask("a",prompt(rows,"a"))
    if val not in eligible(rows):
        val=ask("check",prompt(rows[::-1],"check"))
    return val
