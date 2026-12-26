"""Reuse conditional marginals outside double commits."""
from .coupled_terminal import Endgame,healthy,compile_event,audit,EXTRA
from .pair_v0961 import Posterior
from .pair_v0962 import bounded


def split(law,b,a):
    c,d=law.pc[b],law.pc[a]
    x,y=law.ok[:,b],law.ok[:,a]
    if law.cover[b].isdisjoint(law.cover[a]):
        return float(law.mass@(x*y)),0.
    j=min(c,d)
    s=law.ok[:,0]
    p=(x-(1-c)*s)/c
    q=(y-(1-d)*s)/d
    fixed=float(law.mass@(s*((1-c-d+j)+(c-j)*p+(d-j)*q)))
    return fixed,j


class ReducedQueue(Posterior):
    def __init__(self,law,b,a):
        if len(b)!=1 or len(a)!=1:
            super().__init__(law,b,a)
            return
        self.heap,self.generation,self.seq=[],{},0
        self.nodes,self.jobs=0,{}
        self.done,j=split(law,b[0],a[0])
        if j:
            self.guard=(1<<len(law.axes))-1
            self.good=healthy(law.mass,len(law.axes))
            mask,rules=compile_event(law,b,a,set(b+a))
            self.rules=[rules]
            self.add(0,mask,j)


class Reduced(Endgame):
    solver=staticmethod(lambda law,t:bounded(law,t,ReducedQueue))


def make(u,c,limit):
    return Reduced(c,limit)


ARMS={"fast":None,"v63":Reduced}
