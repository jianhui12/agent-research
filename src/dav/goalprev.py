"""Legacy trigger, matched final evidence and submission."""
from .impact141 import probe
from .goal149 import resolve


def trigger(z,p):
    return probe(z)
