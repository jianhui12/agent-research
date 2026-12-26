"""Reconsider the recovery source only, after deciding the action type."""
import numpy as np
from .pair_v0939 import Direct, audit, EXTRA


def alternative(d,groups,wide,cover,rate):
    j=int(np.argmax(d.round(11)))
    g=groups[j]
    if len(g)!=1 or wide[g[0]]<=0:
        return j
    k=max((k for k,h in enumerate(groups) if all(len(cover[i])<3 for i in h)),
          key=lambda k:round(float(d[k]),11))
    return k if d[k]>1e-10 and d[j]-d[k]<=rate*wide[g[0]] else j


class Retarget(Direct):
    def policy(self,m):
        self.replacement=None
        answer=super().policy(m)
        if answer[1]=="recover" and m.meta["upstream"]:
            law=m.law
            d=law.mask@m.d
            k=alternative(d,law.groups,law.wide,law.cover,self.c.lambda_r)
            g=law.groups[k]
            i=self.first(m,g)
            if law.sources[i]!=answer[2]:
                self.replacement=(law.sources[i],float(d[k]),int(len(g)>1))
        return answer

    def decide(self,s):
        # Rolling validates the unconstrained search. Both actions recover,
        # so posterior state is reset identically before the next decision.
        a=super().decide(s)
        if self.replacement:
            v,q,multi=self.replacement
            assert a.action_kind=="recover" and self.previous is None
            a.version_id=v
            log=self.log[-1]
            log.update(plan=["recover",v],retarget=1,multi=multi,
                       debit=log["gain"]-q,gain=q,upstream=0,local=1,exposure=0.)
        return a


def make(u,c,limit):
    return Retarget(c,limit)


ARMS={"fast":None,"v41":Retarget}
EXTRA=EXTRA+("retarget","debit",)
