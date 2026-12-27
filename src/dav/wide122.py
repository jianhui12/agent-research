"""Restore probes for a strict local violation, including copied inputs."""
from .wide_engine import Rule,old_probe


def anomaly(i,x,y,b,c,leaf):
    return old_probe(i,x,y,b,c,leaf) or x is None or y is None or y<=x


RULE=Rule(probe=anomaly)
