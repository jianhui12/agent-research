"""Do not skip a solitary target. Process siblings together on any alarm."""
from dataclasses import replace
from .wide128 import probe as anomalous
from .wide130 import RULE as previous


def quiet_group(t,old,i,x):
    group=[j for j in t["leaves"] if t["parent"][j]==t["parent"][i]]
    return len(group)>1 and not any(
        anomalous(j,x,old[j],*t["spec"][j][1:],True) for j in group)


RULE=replace(previous,group_skip=quiet_group)
