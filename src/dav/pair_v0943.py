"""A label outside the first local closure can still inform its siblings."""
import numpy as np
from .pair_v0942 import Screened, audit, EXTRA


def augment(m,d):
    law=m.law
    if not m.n or len(d)==len(m.d):
        return d
    side=m.side@law.mask.T
    index={g:j for j,g in enumerate(law.groups)}
    for i in range(1,len(m.d)):
        siblings=[index[tuple(x for x in g if x!=i)]
                  for g in law.groups if i in g and len(g)>1]
        valid=[j for j,v in enumerate(m.vs) if v not in law.cover[i]]
        if not siblings or not valid or m.d[i]<=0:
            continue
        net=side[:,:,[0]+siblings].max(2).sum(1)-m.fee
        d[i]+=max(0.,float(net[valid].max()))
    return d


class Interleave(Screened):
    def scores(self,m):
        d,v=super().scores(m)
        old=float(max(d.max(),v.max(initial=-np.inf)))
        augment(m,d)
        m.meta["added"]=int(d.max()>old+1e-8)
        return d,v


def make(u,c,limit):
    return Interleave(c,limit)


ARMS={"fast":None,"v43":Interleave}
EXTRA=EXTRA+("added",)
