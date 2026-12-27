"""Quiet singleton under the existing binding. Forced children bypass this rule."""
from .impact134 import probe as previous


def probe(z):
    if z.choices==1 and not z.alarm:
        return False
    return previous(z)
