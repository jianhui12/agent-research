"""Reopen the suffix without changing the first v67 recovery."""
import numpy as np
from .pair_moments import Rolling,loss_grid
from .pair_v0945 import adverse
from .pair_v0953 import Symmetric
from .pair_v0967 import Separator
from .coupled_terminal import TwinLaw,Endgame
from .stability31 import common


class LedgerLaw(TwinLaw):
    def __init__(self,*args):
        self.rise={}
        super().__init__(*args)
        self.change=np.asarray(self.pc)*self.delta
        self.increase=np.zeros_like(self.change)
        for i,x in self.rise.items():
            self.increase[:,i]=x

    def observe_success(self,i,t,new,axes,q,remove):
        super().observe_success(i,t,new,axes,q,remove)
        old=self.old.reshape(tuple(2 if x in self.axes else 1 for x in axes))
        self.rise[i]=t.p_commit*adverse(q,old,loss_grid(t.candidate,self.c,axes),
                                      remove,self.mass)


def terms(law,group,weight):
    # Conditional semantic joint under a fixed disjoint group versus stop.
    s=law.old==0
    ok=law.ok[:,group]
    delta=law.change@law.mask[group]
    lost=(weight*s)@(1.-ok)
    severity=-(weight*s)@delta
    rescue=(weight*(~s))@ok
    return np.array([lost,severity,rescue,weight@delta],float)


def ledger(law,i):
    return tuple(float(x) for x in terms(law,i,law.mass))+(float(law.mass@law.increase[:,i]),)


class Reopen(Separator):
    law_class=LedgerLaw
    pending=None
    stage="root"
    opened=False

    def policy(self,m):
        self.pick=None
        if self.opened:
            return Symmetric.policy(self,m)
        a=Endgame.policy(self,m)
        if self.pick:
            self.opened=True
        return a

    def decide(self,s):
        if self.pending:
            name,v=self.pending
            self.stage="rb" if s.current_version_id(name)==v else "cm"
            self.pending=None
        a=Rolling.decide(self,s)
        t=self.log[-1]
        if self.pick:
            a.version_id=self.pick[0]
            t["plan"]=["recover",a.version_id]
        t["stage"]=self.stage
        if a.action_kind=="recover":
            v=a.version_id
            self.pending=s.graph.versions[v].node_id,v
            i=self.law.sources.index(v)
            t["lost"],t["severity"],t["saved"],t["decrease"],t["rise"]=ledger(self.law,i)
        return a


EXTRA=("offers","admit","nodes","cputime","lost","severity","saved","rise","decrease",
       "changed_choice","cut","tested","branch_cost","branch_lost","branch_damage")


def audit(r):
    common(r["arms"])
    for name,a in r["arms"].items():
        if name=="fast":
            continue
        assert a["offers"]<=1
        for t in a["trace"]:
            if "lost" in t:
                assert -1e-8<=t["lost"]<=1+1e-8
                assert -1e-8<=t["severity"]<=t["rise"]+1e-8
                assert t["severity"]<=60*t["lost"]+1e-8
        assert a["rollbacks"]==sum(y["stage"]=="rb" and x["plan"][0]=="recover"
                                    for x,y in zip(a["trace"],a["trace"][1:]))


def make(u,c,limit):
    return Reopen(c,limit)


ARMS={"fast":None,"v68":Reopen}
