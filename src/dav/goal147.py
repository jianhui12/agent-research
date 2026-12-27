"""Keep the committed prefix separate from the improvable suffix."""
from math import prod
from .goal142 import forced
from .goal146 import resolve


def gains(z,p):
    return (.70-1/z.peers)*prod(p["prior"])*prod(max(.85,q) for q in p["later"])


def trigger(z,p):
    rule=forced(z)
    if rule is not None:
        return rule
    gain=gains(z,p)
    fee=z.cost+(1-1/z.peers)*z.future_cost
    p.update(gain=gain,fee=fee)
    return gain>=.008*fee
