"""Rank only the already-requested continuation tests by constrained net value."""
import numpy as np
from .pair_v0969 import report
from .pair_v0974 import branches
from .pair_v0975 import allocate
from .pair_v0976 import PairAllocation,paired,EXTRA,audit,suffix_stats


def option(m,w,i,b):
    q,g,r=branches(m,w,i)
    ids=paired(q,g,r,b)
    value=float(g[0,ids[0]]+g[1,ids[1]]-m.fee[i])
    return value,i,q,ids,r[np.arange(2),ids]


def rank(m,w,current,b):
    b=np.asarray(b,dtype=float)
    best=option(m,w,current,b)
    first=best[0]
    for i in range(m.n):
        if i!=current:
            test=option(m,w,i,b)
            if test[0]>best[0]+1e-10:
                best=test
    return first,best


class Rank(PairAllocation):
    def weights(self,t):
        self.w=super().weights(t)
        return self.w

    def decide(self,s):
        a=super().decide(s)
        if self.stage=="root" or a.action_kind!="verify":
            return a
        t=self.log[-1]
        m=self.current
        b=np.subtract(self.caps,self.paid)
        old=m.vs.index(a.version_id)
        first,(value,i,q,ids,r)=rank(m,self.w,old,b)
        delta=allocate(q,b,r)
        v=m.vs[i]
        assert value>=first-1e-10
        self.pending_transfer=(v,delta)
        self.previous=v
        report(m,i,ids)
        t.update({k:m.meta[k] for k in ("tested","branch_cost","branch_lost",
                                        "branch_damage","branches")})
        assert abs(value+t["branch_cost"])<1e-7
        t.update(plan=["verify",v],proposed=t["plan"],proposed_gain=t["gain"],
                 gain=value,review_gain=value-first,refine=int(i!=old),
                 allowance=int(np.any(delta)),label_p=q.tolist(),
                 reserve=(b-delta).tolist(),forecast=ids.tolist())
        a.version_id=v
        return a


EXTRA=EXTRA+("refine","review_gain")


def make(u,c,limit):
    return Rank(c,limit)


ARMS={"fast":None,"v77":Rank}
