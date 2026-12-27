"""Veto a staged closure only when anomalies cover all terminal paths."""
from .source119 import allow, probe, protect, inconsistent


def commit(v,i,stage):
    blocked=set()
    for j in v.closure(i):
        x=v.oldx[j] if i==j else stage[v.parent[j]]
        if inconsistent(v,j,x,stage[j]):
            blocked.update(v.leaves(j))
    return bool(set(v.leaves(i))-blocked)
