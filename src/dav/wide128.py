"""Reject a second class of residue aliases before skipping a probe."""
from dataclasses import replace
from .wide127 import RULE as previous


def probe(i,x,y,b,c,leaf):
    return (previous.probe(i,x,y,b,c,leaf) or
            (y%10-(x%10)*(b%10)-c%10)%10!=0)


RULE=replace(previous,probe=probe)
