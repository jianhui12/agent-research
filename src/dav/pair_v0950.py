"""Source-only intervention after the timing decision."""
import numpy as np
from .pair_v0948 import redirect
from .pair_v0949 import Shared, audit, EXTRA


def shortlist(g,p,w,b,bonus,price):
    score=g+bonus*p-price*w
    return np.flatnonzero((g>0)&(w<=w[b]+1e-10)&(score>score[b]+1e-9)),score


class Every(Shared):
    def choose(self,m,b):
        law=m.law
        g=m.d+law.mass@law.damage
        p=law.mass@law.ok
        w=np.asarray(law.wide)
        weights=[t.error_loss for t in self.c.targets]
        ids,score=shortlist(g,p,w,b,min(weights),self.c.lambda_r)
        m.meta["active"]=len(ids)
        for a in sorted(ids,key=lambda i:-score[i]):
            lo,hi=law.interval(b,a)
            if hi*sum(weights)<=self.c.lambda_r:
                return int(a),float(g[a]),lo,hi
        return None

    def policy(self,m):
        act=super().policy(m)
        self.new=None
        if act[1]=="recover":
            b=m.law.sources.index(act[2])
            self.new=self.choose(m,b)
            if self.new is not None:
                i,_,lo,hi=self.new
                redirect(m,i)
                m.meta.update(switches=1,before=act[2],source_lo=lo,source_hi=hi)
        return act

    def decide(self,s):
        # Preserve the parent's fallback check and record the changed
        # source's unpriced one-step value separately from its proposal.
        a=super().decide(s)
        if self.new is not None:
            i,g,_,_=self.new
            assert a.action_kind=="recover" and self.previous is None
            a.version_id=self.law.sources[i]
            t=self.log[-1]
            t.update(plan=["recover",a.version_id],proposal=t["gain"],gain=g)
        return a


def make(u,c,limit):
    return Every(c,limit)


ARMS={"fast":None,"v50":Every}
EXTRA=EXTRA+("active","switches","source_hi",)
