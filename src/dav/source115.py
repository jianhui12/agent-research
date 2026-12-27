"""Audit the old source only when the entire downstream prefix agrees."""
from .source114 import allow as valid, probe


def allow(v,i,y):
    return valid(v,i,y) and (bool(v.changed(i)) or v.audit(i)=="fail")
