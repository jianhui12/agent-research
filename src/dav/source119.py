"""Defer a suspect leaf edit on the still-live parent version."""
from .source118 import allow, probe


def inconsistent(v,j,x,y):
    p=v.product(j,x)
    return p is not None and not 0<y-p<10**v.digits[j]


def protect(v,j):
    return inconsistent(v,j,v.oldx[j],v.prefix[j])
