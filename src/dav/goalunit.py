"""Ablation: replace all other binding chances by one."""
from .goal151 import certificates,resolve,trigger as selected


def trigger(z,p):
    p.update(prior=[],later=[])
    return selected(z,p)
