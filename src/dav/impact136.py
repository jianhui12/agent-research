"""Charge unaffected leaves by the same loss test as local sources."""
from .impact135 import probe as previous
from .impact133 import ambiguity


def probe(z):
    if z.leaf and not z.alarm:
        return ambiguity(z)*z.loss>=z.cost
    return previous(z)
