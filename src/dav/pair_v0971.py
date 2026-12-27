"""Pay for expected upward increments in target error as well as crossings."""
from .pair_v0970 import Budget,suffix_stats,EXTRA,audit as previous


class JointBudget(Budget):
    caps=(.05,1.)


def audit(r):
    previous(r)
    for name,a in r["arms"].items():
        if name!="fast":
            assert a["pay_p"]<=.05+1e-8 and a["pay_d"]<=1.+1e-8


def make(u,c,limit):
    return JointBudget(c,limit)


ARMS={"fast":None,"v71":JointBudget}
