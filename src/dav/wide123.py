"""Blindly re-add only on coarse positive-increment violations."""
from dataclasses import replace
from .wide122 import RULE as previous


def review(flags,b,c,leaf):
    return flags[0]


RULE=replace(previous,review=review)
