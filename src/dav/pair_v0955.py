"""Charge the unpriced opportunity cost of every accepted priced plan."""
from copy import copy
import numpy as np
from .pair_moments import Menu
from .pair_v0953 import Symmetric
from .pair_v0954 import AccountLaw, cap, audit, EXTRA


def unpack(m):
    law=copy(m.law)
    law.g=law.g+law.c.lambda_r*np.asarray(law.wide)[None,:]
    return Menu(m.s,law,m.vs)


def exposure(m,d,v):
    j=int(np.argmax(np.r_[d,v].round(11)))
    w=np.asarray(m.law.wide)
    if j<len(d):
        return float(m.law.mask[j]@w)
    i=j-len(d)
    ids=m.side[i].argmax(1)
    return float(m.b[i]@w[ids])


def reserve(left,g,q):
    gap=max(0.,g-q)
    return (True,left-gap) if gap<=left else (False,left)


class Bank(Symmetric):
    law_class=AccountLaw

    def __init__(self,c,limit):
        super().__init__(c,limit)
        self.left=c.lambda_r

    def policy(self,m):
        raw=unpack(m)
        ordinary=super().policy(raw)
        priced=super().policy(m)
        q=priced[0]+self.c.lambda_r*exposure(m,*self.scores(m))
        g=ordinary[0]
        if q>g+1e-8:
            raise ArithmeticError("pricing correction")
        last=self.left
        use,self.left=reserve(last,g,q)
        if not use:
            m.meta.update(raw.meta)
        a,kind,u=priced if use else ordinary
        chosen=q if use else g
        law=m.law
        z=m.loss+law.bonus*float(law.mass@(law.old>0))-g
        fee=0.
        if kind=="verify":
            fee=self.c.lambda_v*m.s.graph.versions[u].verify_cost
        elif kind=="recover":
            fee=self.c.lambda_r*law.spends[law.sources.index(u)]
        k=m.s.budgets.verification_remaining+m.s.budgets.recovery_remaining+1
        bound=cap(z+last,fee,2*law.bonus,k)
        m.meta.update(terminal_cap=bound,cert=int(bound<1-1e-9),
                      initial_cap=bound if not self.log else 0.,denied=int(not use),
                      debit=last-self.left,remaining=self.left,anchor=g)
        return chosen,kind,u


def make(u,c,limit):
    return Bank(c,limit)


ARMS={"fast":None,"v55":Bank}
EXTRA=EXTRA+("denied","debit",)
