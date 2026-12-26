"""One-recovery terminal counterfactuals on shared old variables."""
import numpy as np
from .pair_moments import loss_grid
from .pair_v0945 import HarmLaw
from .pair_v0946 import unpriced
from .pair_v0947 import Constrained, audit, EXTRA


def bounds(mass,p,q):
    return (float(mass@np.maximum(p-q,0.)),
            float(mass@np.minimum(p,1.-q)))


def success(q,loss,remove,mass):
    num=(q*(loss==0)).sum(axis=remove).reshape(-1)
    return np.clip(np.divide(num,mass,out=np.zeros_like(num),where=mass>0),0.,1.)


class OutcomeLaw(HarmLaw):
    def __init__(self,*args):
        self.fresh={}
        super().__init__(*args)
        if any(t.error_loss<=0 for t in self.c.targets):
            raise ValueError("positive target losses required")
        self.start=(self.old==0).astype(float)
        self.ok=np.broadcast_to(self.start[:,None],self.g.shape).copy()
        for i,z in self.fresh.items():
            self.ok[:,i]=(1-self.pc[i])*self.start+self.pc[i]*z

    def _joint_provider(self,s,obs,keep):
        axes,q=super()._joint_provider(s,obs,keep)
        if hasattr(self,"mass"):
            remove=tuple(j for j,x in enumerate(axes) if x not in self.axes)
            self.fresh[len(self.pc)-1]=success(q,loss_grid(s,self.c,axes),remove,self.mass)
        return axes,q

    def interval(self,b,a):
        if b==a:
            return 0.,0.
        return bounds(self.mass,self.ok[:,b],self.ok[:,a])


def record(m,b,a):
    law=m.law
    lo,hi=law.interval(b,a)
    p,q=law.mass@law.ok[:,[b,a]]
    if lo+1e-9<max(0.,p-q) or hi>min(p,1-q)+1e-9 or hi+1e-9<lo:
        raise ArithmeticError("invalid conditional bounds")
    m.meta.update(conflict=1,old_p=float(p),new_p=float(q),lower=lo,upper=hi,
                  old_src=law.sources[b],new_src=law.sources[a])
    return lo,hi


def redirect(m,j):
    law=m.law
    wide=len(law.cover[j])>=3
    m.meta.update(multi=0,local=int(not wide),upstream=int(wide),
                  exposure=float(law.wide[j]))


class Guard(Constrained):
    law_class=OutcomeLaw

    def policy(self,m):
        act=super().policy(m)
        if act[1]!="recover" or not m.meta.get("reopened"):
            return act
        raw=unpriced(m)
        if raw[1]!="recover" or raw[2]==act[2]:
            return act
        law=m.law
        b,a=[law.sources.index(v) for v in (raw[2],act[2])]
        _,hi=record(m,b,a)
        if (hi*sum(t.error_loss for t in self.c.targets)<=self.c.lambda_r
                and law.wide[a]<=law.wide[b]+1e-10):
            m.meta["accepted"]=1
            return act
        m.meta["refused"]=1
        redirect(m,b)
        return raw


def make(u,c,limit):
    return Guard(c,limit)


ARMS={"fast":None,"v48":Guard}
EXTRA=EXTRA+("conflict","accepted","refused","upper","lower",)
