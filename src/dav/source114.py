"""Reject exact input copies for positive, strictly increasing steps only."""
from .source113 import probe


def allow(v,i,y):
    return i==0 or y!=v.oldx[i]
