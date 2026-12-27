"""Ablate the disagreement exception for unit multipliers."""
from .source114 import allow


def probe(v,i):
    return v.scale[i]!=1
