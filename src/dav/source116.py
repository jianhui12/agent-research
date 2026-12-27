"""Bound exploration depth on paths without disagreement."""
from .source114 import allow


def probe(v,i):
    return bool(v.changed(i)) or i in v.parent[4:]
