"""Probability that a fixed, fully reserved local portfolio rescues a task."""
import numpy as np
from .pair_v0942 import ScreenLaw, Screened, audit, EXTRA
from .pair_v0948 import success


def compose(healthy,covered,parts,g):
    out=np.ones_like(next(iter(healthy.values())),dtype=float)
    remaining=set(healthy)
    for i in g:
        if not covered[i]<=remaining:
            raise ValueError("overlapping targets")
        out*=parts[i]
        remaining-=covered[i]
    for t in remaining:
        out*=healthy[t]
    return out


class GroupLaw(ScreenLaw):
    def __init__(self,s,c,vs,sources):
        self.targets={t.logical_node_id:s.current_version_id(t.logical_node_id)
                      for t in c.targets}
        self.fresh={}
        super().__init__(s,c,vs,sources)
        if any(t.error_loss<=0 for t in c.targets):
            raise ValueError("positive losses required")
        healthy={}
        for name,v in self.targets.items():
            shape=tuple(2 if x==v else 1 for x in self.axes)
            healthy[name]=np.broadcast_to(np.array([1.,0.]).reshape(shape),
                                          (2,)*len(self.axes)).reshape(-1)
        self.covered=[{k for k,v in self.targets.items() if v in nodes}
                      for nodes in self.cover]
        parts={}
        for i,goals in enumerate(self.covered[1:],1):
            old=np.ones_like(self.mass)
            for k in goals:
                old*=healthy[k]
            parts[i]=(1-self.pc[i])*old+self.pc[i]*self.fresh.get(i,old)
        self.ok=np.column_stack([compose(healthy,self.covered,parts,g) for g in self.groups])
        self.rescue=self.ok*(self.old>0)[:,None]
        self.bonus=min(t.error_loss for t in c.targets)

    def observe_success(self,i,t,new,axes,q,remove):
        zeros=np.ones((1,)*len(axes))
        for name,old in self.targets.items():
            if old in self.cover[i]:
                v=t.candidate.current_version_id(name)
                assert v in axes
                shape=tuple(2 if x==v else 1 for x in axes)
                zeros=zeros*np.array([1.,0.]).reshape(shape)
        self.fresh[i]=success(q,1.-zeros,remove,self.mass)


def augmented(m,d):
    law=m.law
    w=law.mass[:,None]*law.rescue*law.bonus
    total=w.sum(0)
    x=m.f.T@w[:,:len(m.d)]
    side=m.side+np.stack((x,total[:len(m.d)]-x),axis=1)
    return d+total,side.max(2).sum(1)-m.fee


class Rescue(Screened):
    law_class=GroupLaw

    def scores(self,m):
        d,v=super().scores(m)
        a,b=augmented(m,d)
        m.meta["alt"]=int(np.argmax(np.r_[a,b].round(11))!=np.argmax(np.r_[d,v].round(11)))
        return a,b


def make(u,c,limit):
    return Rescue(c,limit)


ARMS={"fast":None,"v52":Rescue}
EXTRA=EXTRA+("alt",)
