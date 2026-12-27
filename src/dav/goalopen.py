"""Ablation: examine every unresolved choice, with the same certificates."""
from .goal142 import forced
from .goal151 import certificates,resolve


def trigger(z,p):
    return not p["certified"] and forced(z) is not False
