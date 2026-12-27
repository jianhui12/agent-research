"""Spend a second review only on a failed first addition."""
from dataclasses import replace
from .wide129 import RULE as previous
from .wide_bank import signals


def failed(p,y,c):
    f=signals(p,y,c)
    return y is None or f[0] or f[2]


RULE=replace(previous,repeat=failed)
