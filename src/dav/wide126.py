"""Skip a consistent leaf only while its original parent is live."""
from dataclasses import replace
from .wide125 import RULE as previous


def suspect(x,y,b,c):
    return (x is None or y is None or y<=x or
            (y%9-(x%9)*(b%9)-c%9)%9!=0)


def probe(i,x,y,b,c,leaf):
    if leaf:
        return suspect(x,y,b,c)
    return previous.probe(i,x,y,b,c,leaf)


RULE=replace(previous,probe=probe)
