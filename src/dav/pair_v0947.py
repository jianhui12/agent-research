"""Minimum adverse exposure subject to a local V1 gain floor on reopening."""
from copy import copy
import numpy as np
from .pair_moments import Menu
from .pair_v0945 import HarmAware, audit, EXTRA


def pick(q,r,baseline):
    feasible=np.flatnonzero(q>=baseline/2)
    if not feasible.size:
        raise ArithmeticError("lost baseline")
    return int(feasible[np.lexsort((-q[feasible],r[feasible]))[0]])


def options(m,law):
    charge=law.damage+law.c.lambda_r*np.asarray(law.wide)[None,:]
    w=law.mass[:,None]*charge
    risk=w.sum(0)
    x=m.f.T@w
    y=risk-x
    branch=m.side[:,0,:,None]+m.side[:,1,None,:]-m.fee[:,None,None]
    cost=x[:,:,None]+y[:,None,:]
    return (np.r_[law.mask@m.d,branch.ravel()],
            np.r_[law.mask@risk,cost.ravel()])


class Constrained(HarmAware):
    def policy(self,m):
        result=super().policy(m)
        if result[1]!="stop":
            return result
        law=copy(m.law)
        law.g=law.g+law.damage
        raw=Menu(m.s,law,m.vs)
        G=raw.v1[0]
        if G<=1e-8:
            return result
        q,r=options(raw,law)
        j=pick(q,r,G)
        m.meta.update(reopened=1,ordinary=G,risk=float(r[j]),
                      alternate=int(q[j]<G-1e-9))
        if j<len(law.groups):
            g=law.groups[j]
            i=self.first(raw,g)
            wide=len(law.cover[i])>=3
            m.meta.update(upstream=int(wide),local=int(not wide),
                          exposure=float(law.wide[i]),multi=int(len(g)>1))
            return float(q[j]),"recover",law.sources[i]
        v=(j-len(law.groups))//len(raw.d)**2
        return float(q[j]),"verify",raw.vs[v]


def make(u,c,limit):
    return Constrained(c,limit)


ARMS={"fast":None,"v47":Constrained}
EXTRA=EXTRA+("reopened","alternate",)
