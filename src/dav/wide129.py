"""Keep all terminal probes while screening intermediates."""
from dataclasses import replace
from .wide128 import RULE as previous


def probe(i,x,y,b,c,leaf):
    return leaf or previous.probe(i,x,y,b,c,leaf)


RULE=replace(previous,probe=probe)
