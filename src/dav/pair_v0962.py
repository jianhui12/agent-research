"""Short circuit the same conjunctive certificate before and during search."""
from .coupled_terminal import Endgame,audit,EXTRA
from .pair_v0959 import LIMIT
from .pair_v0961 import Posterior


def easy(law,t):
    lo,hi=max(0.,t.p-t.q),min(t.p,1.-t.q)
    if (t.cost>law.c.lambda_r+1e-10 or t.width>1e-10
            or hi<=.05+1e-10 or lo>.05+1e-10):
        return dict(lo=lo,hi=hi,nodes=0,complete=int(hi-lo<1e-12))


def bounded(law,t,engine=Posterior):
    known=easy(law,t)
    if known is not None:
        return known
    f=engine(law,t.b,t.a)
    while f.jobs and f.nodes<LIMIT and t.p-f.done>.05+1e-10:
        f.advance()
    lo,hi=f.limits(t.p,t.q)
    return dict(lo=lo,hi=hi,nodes=f.nodes,complete=int(not f.jobs))


class Short(Endgame):
    solver=staticmethod(bounded)


def make(u,c,limit):
    return Short(c,limit)


ARMS={"fast":None,"v62":Short}
