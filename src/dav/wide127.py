"""Use the same local anomaly trigger at internal nodes and targets."""
from dataclasses import replace
from .wide126 import RULE as previous,suspect


def probe(i,x,y,b,c,leaf):
    return suspect(x,y,b,c)


RULE=replace(previous,probe=probe)
