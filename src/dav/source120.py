"""Atomic veto after complete staging, retaining the charged trace."""
from .source119 import allow, probe, protect, inconsistent


def commit(v,i,stage):
    for j in v.closure(i):
        x=v.oldx[j] if i==j else stage[v.parent[j]]
        if inconsistent(v,j,x,stage[j]):
            return False
    return True
