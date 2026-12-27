"""Detect coarse and residue failures, including same-scale carry errors."""
from dataclasses import replace
from .wide124 import RULE as previous


def review(flags,b,c,leaf):
    return flags[0] or flags[2]


RULE=replace(previous,review=review)
