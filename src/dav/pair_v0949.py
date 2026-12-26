"""Disintegrate opportunity loss on shared operation successes."""
import numpy as np
from .pair_v0948 import OutcomeLaw, Guard, audit, EXTRA


def split(t,p,q,c,d,j):
    fixed=(c-j)*p*(1-t)+(d-j)*t*(1-q)
    return fixed+j*np.maximum(p-q,0.),fixed+j*np.minimum(p,1-q)


class SharedLaw(OutcomeLaw):
    def interval(self,b,a):
        if b==a:
            return 0.,0.
        if not self.pc[b] or not self.pc[a]:
            return super().interval(b,a)
        c,d=self.pc[b],self.pc[a]
        j=c*d if self.cover[b].isdisjoint(self.cover[a]) else min(c,d)
        lo,hi=split(self.start,self.fresh[b],self.fresh[a],c,d,j)
        return float(self.mass@lo),float(self.mass@hi)


def survey(m,b):
    law=m.law
    count=improved=0
    shrink=0.
    for a in range(1,len(m.d)):
        if a==b or not law.pc[a]:
            continue
        lo,hi=OutcomeLaw.interval(law,b,a)
        l,h=law.interval(b,a)
        if l<lo-1e-9 or h>hi+1e-9 or l>h+1e-9:
            raise ArithmeticError("inconsistent bounds")
        count+=1
        shrink+=hi-h
        improved+=int(hi-h>1e-9)
    m.meta.update(offers=count,coupled=improved,shrink=shrink)


class Shared(Guard):
    law_class=SharedLaw

    def policy(self,m):
        act=super().policy(m)
        if act[1]=="recover":
            survey(m,m.law.sources.index(act[2]))
        return act


def make(u,c,limit):
    return Shared(c,limit)


ARMS={"fast":None,"v49":Shared}
EXTRA=EXTRA+("offers","coupled","shrink",)
