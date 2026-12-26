"""Use wide success with no leaked error from old boundary inputs."""
import numpy as np
from .coupled_terminal import Endgame,audit,EXTRA
from .pair_v0962 import easy
from .pair_v0963 import Reduced,split


def interval(law,t,attenuate=None):
    if len(t.a)!=1 or len(t.b)!=1:
        return
    w,n=sorted(t.a+t.b,key=lambda i:-len(law.cover[i]))
    if not law.cover[n]<law.cover[w]:
        return
    fixed,j=split(law,w,n)
    g=law.outcomes[n]
    c=law.pc[w]
    z=(law.ok[:,w]-(1-c)*law.ok[:,0])/c
    packed=np.arange(len(z))
    positions={v:i for i,v in enumerate(reversed(law.axes))}
    def error(v):
        return (packed>>positions[v])&1
    for u in law.targets.values():
        if u not in law.cover[n]:
            z*=1-error(u)
    ceiling=float(law.mass@z)
    fresh={g.logical_nodes[g.versions[u].node_id].current_version_id for u in law.cover[n]}
    boundary={}
    for v in sorted(fresh):
        for u in g.graph.predecessors(v):
            if u in law.cover[w]:
                r=g.graph.edges[u,v]["propagation_prob"]
                boundary[v]=boundary.get(v,1.)*(1.-r*error(u))
    if attenuate:
        boundary=attenuate(law,g,fresh,boundary)
    for factor in boundary.values():
        z*=factor
    floor=float(law.mass@z)
    lo=max(0.,t.p-t.q,t.p-fixed-j*ceiling)
    hi=min(t.p,1.-t.q,t.p-fixed-j*floor)
    if lo>hi+1e-8:
        raise ArithmeticError("boundary bounds")
    return lo,max(lo,hi)


def certify(law,t,attenuate=None,fallback=Reduced.solver):
    known=easy(law,t)
    if known is not None:
        return known
    bounds=interval(law,t,attenuate)
    if bounds:
        lo,hi=bounds
        if hi<=.05+1e-10 or lo>.05+1e-10:
            return dict(lo=lo,hi=hi,complete=int(hi-lo<1e-12),nodes=0)
    return fallback(law,t)


class Boundary(Endgame):
    solver=staticmethod(certify)


def make(u,c,limit):
    return Boundary(c,limit)


ARMS={"fast":None,"v64":Boundary}
