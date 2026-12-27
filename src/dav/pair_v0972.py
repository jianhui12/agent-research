"""Signed predictable change of two terminal losses vs an immutable stop."""
import numpy as np
from .exact_belief import count_eliminations
from .pair_moments import joint
from .pair_v0971 import JointBudget,suffix_stats,audit,EXTRA


def restrict(axes,p,keep,anchor):
    assert set(anchor)<=set(axes)
    assert tuple(u for u in axes if u in keep)==tuple(keep)
    drop=tuple(j for j,v in enumerate(axes) if v not in keep)
    t=p.copy()
    for j,v in enumerate(axes):
        if v in anchor:
            t.reshape(-1,2,1<<(len(axes)-1-j))[:,1,:]=0.
    return t.sum(axis=drop).reshape(-1)


def drift(law,w,i):
    return (float(w@((law.old==0)-law.ok[:,i])),
            float(-w@law.change[:,i]))


class Anchored(JointBudget):
    anchor=None

    def policy(self,m):
        if self.stage!="root" and self.anchor is None:
            self.anchor=frozenset(m.law.targets.values())
        return super().policy(m)

    def weights(self,t):
        law=self.current.law
        if self.anchor==frozenset(law.targets.values()):
            return law.mass*(law.old==0)
        s=self.current.s
        used=self.used
        with count_eliminations(self.charge):
            axes,p=joint(s,s.observations,self.anchor|set(law.axes))
        t["width"]=max(t["width"],len(axes))
        t["extra"]=self.used-used
        t["spent"]+=t["extra"]
        w=restrict(axes,np.ascontiguousarray(p),law.axes,self.anchor)
        assert np.all(w>=0.) and np.all(w<=law.mass+1e-8)
        return w

    def debit(self,t):
        law=self.current.law
        self.w=self.weights(t)
        d=drift(law,self.w,law.sources.index(t["plan"][1]))
        t.update(tight=int(d[1]<t["rise"]-1e-8),anchored_p=d[0],anchored_d=d[1])
        return d


def make(u,c,limit):
    return Anchored(c,limit)


ARMS={"fast":None,"v72":Anchored}
