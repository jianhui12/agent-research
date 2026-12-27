"""Gate quiet paths by observable operation type."""
from .source114 import allow


def probe(v,i):
    return bool(v.changed(i)) or v.scale[i]!=1
