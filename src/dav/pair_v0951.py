"""Positive association after conditioning on common target necessities."""
import numpy as np
from .pair_v0949 import SharedLaw
from .pair_v0950 import Every, audit, EXTRA


def shared_upper(p,q,r):
    if not r:
        return np.zeros_like(p)
    return p*np.maximum(0.,1-q/r)


class AssociatedLaw(SharedLaw):
    def __init__(self,s,c,vs,sources):
        self.required={}
        self.targets={t.logical_node_id for t in c.targets}
        self.old_ids=set(s.graph.versions)
        super().__init__(s,c,vs,sources)

    def observe_success(self,i,t,new,axes,q,remove):
        # Presence of this hook also retains every current input in X.
        s=t.candidate
        keys={}
        for name in self.targets:
            v=s.current_version_id(name)
            if v not in self.old_ids:
                # Derived targets always use recomputation in this benchmark.
                a=s.graph.versions[v]
                if a.metadata.get("repair_mode")=="replay" and s.graph.graph.in_degree(v):
                    keys[v]=1-a.intrinsic_error_prob
        self.required[i]=keys

    def interval(self,b,a):
        lo,hi=super().interval(b,a)
        if b==a or not self.pc[b] or not self.pc[a]:
            return lo,hi
        x,y=self.required[b],self.required[a]
        r=1.
        for k in sorted(x.keys() & y.keys()):
            if x[k]==y[k]:
                r*=x[k]
        p,q=self.fresh[b],self.fresh[a]
        j=self.pc[b]*self.pc[a] if self.cover[b].isdisjoint(self.cover[a]) else min(self.pc[b],self.pc[a])
        saving=j*float(self.mass@(np.minimum(p,1-q)-shared_upper(p,q,r)))
        out=max(lo,hi-saving)
        if out>hi+1e-9 or hi-saving<lo-1e-9:
            raise ArithmeticError("association bound")
        self.tight+=int(saving>1e-9)
        self.necessary+=int(r<1. and saving>1e-9)
        return lo,out


class Associated(Every):
    law_class=AssociatedLaw

    def policy(self,m):
        m.law.tight=m.law.necessary=0
        a=super().policy(m)
        m.meta.update(tight=m.law.tight,necessary=m.law.necessary)
        return a


def make(u,c,limit):
    return Associated(c,limit)


ARMS={"fast":None,"v51":Associated}
EXTRA=EXTRA+("tight","necessary",)
