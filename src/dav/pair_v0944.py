"""Credit an intervening observation only under zero adaptation regret."""
import numpy as np
from .pair_v0942 import Screened, audit, EXTRA


def safe_credit(side,indices,valid,fee):
    forced=side[:,:,indices].max(2)
    gap=(side.max(2)-forced).sum(1)
    valid=valid & (gap<=1e-9)
    return float((forced.sum(1)-fee)[valid].max(initial=0.))


class Exchange(Screened):
    def scores(self,m):
        d,v=super().scores(m)
        if not m.n or len(d)==len(m.d):
            return d,v
        law=m.law
        side=m.side@law.mask.T
        old=float(max(d.max(),v.max()))
        for i in range(1,len(m.d)):
            indices=[j for j,g in enumerate(law.groups) if i in g]
            if len(indices)<2 or m.d[i]<=0:
                continue
            valid=np.array([x not in law.cover[i] for x in m.vs])
            d[i]=max(d[i],safe_credit(side,indices,valid,m.fee))
        m.meta["added"]=int(d.max()>old+1e-8)
        return d,v


def make(u,c,limit):
    return Exchange(c,limit)


ARMS={"fast":None,"v44":Exchange}
EXTRA=EXTRA+("added",)
