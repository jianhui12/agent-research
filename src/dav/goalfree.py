"""Ablation: omit the tool fee, still pay actual query costs."""
from .goal151 import certificates,resolve,trigger as selected


def trigger(z,p):
    p.update(tool=0.,tool_future=0.)
    return selected(z,p)
