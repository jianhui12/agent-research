"""Counterfactual verification after an unaffordable recovery."""
import numpy as np
from .pair_v0969 import report
from .pair_v0972 import drift
from .pair_v0973 import Redirect,utility,available,suffix_stats,EXTRA,audit


def branches(m,w,i):
    law=m.law
    likelihood=np.stack((m.f[:,i],1.-m.f[:,i]))
    q=likelihood@law.mass
    q=q/q.sum()
    # Gain has already been multiplied by the probability of the label.
    g=(likelihood*law.mass)@utility(law)
    r=np.zeros((2,g.shape[1],2))
    for y,p in enumerate(q):
        if p>0.:
            wy=w*likelihood[y]/p
            for j in range(g.shape[1]):
                r[y,j]=drift(law,wy,j)
    return q,g,r


def separate(q,g,r,b):
    ids=np.array([available(g[y],r[y],b)[1] for y in range(2)])
    return float(g[0,ids[0]]+g[1,ids[1]]),ids


class Retest(Redirect):
    pair=staticmethod(separate)

    def decline(self,a,t):
        m=self.current
        best=self.alternatives()[0]
        chosen=None
        b=np.subtract(self.caps,self.paid)
        for i in range(m.n):
            q,g,r=branches(m,self.w,i)
            value,ids=self.pair(q,g,r,b)
            val=value-m.fee[i]
            if val>best+1e-10:
                chosen=i,ids
                best=float(val)
        t["eligible"]=int(bool(m.n))
        if chosen is None:
            return super().decline(a,t)
        i,ids=chosen
        report(m,i,ids)
        for k in ("lost","rise","saved","severity","decrease"):
            t.pop(k,None)
        t.update({k:m.meta[k] for k in ("tested","branch_cost","branch_lost",
                                        "branch_damage","branches")})
        v=m.vs[i]
        self.pending=None
        self.previous=v
        t.update(plan=["verify",v],proposed_gain=t["gain"],gain=best,review=1,
                 multi=0,local=0,upstream=0,exposure=0.)
        a.action_kind,a.version_id,a.reason="verify",v,"conditional feasible review"
        return a


def make(u,c,limit):
    return Retest(c,limit)


ARMS={"fast":None,"v74":Retest}
