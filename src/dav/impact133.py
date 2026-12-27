"""Add an uncalibrated ambiguity times reachable-loss test."""
from .impact132 import probe as mandatory


def ambiguity(z):
    return 1.-1./z.choices if z.choices>1 else 0.


def probe(z):
    return mandatory(z) or ambiguity(z)*z.loss>=1.
