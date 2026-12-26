"""Condition on old inputs. Branch on fresh-to-fresh edges only."""
import numpy as np
from .coupled_terminal import Endgame,audit,EXTRA
from .pair_v0959 import LIMIT
from .pair_v0963 import split,Reduced
from .pair_v0964 import certify
from .pair_v0965 import live


def build(law,b,a):
    incoming,base,need={},{},set()
    for i in (b,a):
        g=law.outcomes[i]
        updated={}
        for u in sorted(law.cover[i]):
            v=g.logical_nodes[g.versions[u].node_id].current_version_id
            updated[u]=v
            h=1.-g.versions[v].intrinsic_error_prob
            assert base.setdefault(v,h)==h
            edges=incoming.setdefault(v,{})
            for x in g.graph.predecessors(v):
                r=g.graph.edges[x,v]["propagation_prob"]
                assert edges.setdefault(x,r)==r
        need.update(updated.get(u,u) for u in law.targets.values())
    return incoming,base,need


def integrate(law,b,a,limit=LIMIT,project=None):
    incoming,base,need=build(law,b,a)
    if project is not None:
        law=project(law,incoming,need)
    positions={v:i for i,v in enumerate(reversed(law.axes))}
    packed=np.arange(len(law.mass))
    def error(v):
        return (packed>>positions[v])&1
    bits,rules={},{}
    def index(v):
        if v not in bits:
            weights=base[v]
            rows=[(0,1.)]
            for u,r in sorted(incoming[v].items()):
                if u in positions:
                    weights=weights*(1.-r*error(u))
                else:
                    bit=index(u)
                    rows=[(m|k,p*q) for m,p in rows for k,q in ((0,1.-r),(bit,r)) if p*q]
            bits[v]=1<<len(bits)
            rules[bits[v]]=weights,rows
        return bits[v]
    mask=0
    mass=law.mass.copy()
    for u in sorted(need):
        if u in positions:
            mass*=1-error(u)
        else:
            mask|=index(u)
    work={mask:mass} if mask else {}
    done=0. if mask else float(mass.sum())
    count=0
    while work and count<limit:
        mask=max(work)
        bit=1<<(mask.bit_length()-1)
        weights,rows=rules[bit]
        x=work.pop(mask)*weights
        for m,p in rows:
            key=(mask^bit)|m
            if not key:
                done+=p*float(x.sum())
            elif key in work:
                work[key]+=p*x
            else:
                work[key]=p*x
        count+=1
    return done,done+sum(float(x.sum()) for x in work.values()),count


def vector(law,t,engine=integrate):
    if len(t.b)!=1 or len(t.a)!=1:
        return Reduced.solver(law,t)
    b,a=t.b[0],t.a[0]
    h,j=split(law,b,a)
    l,u,nodes=engine(law,b,a) if j else (0.,0.,0)
    lo=max(0.,t.p-t.q,t.p-h-j*u)
    hi=min(t.p,1.-t.q,t.p-h-j*l)
    if lo>hi+1e-8:
        raise ArithmeticError("conditional elimination")
    return dict(lo=lo,hi=max(lo,hi),nodes=nodes,complete=int(abs(l-u)<1e-12))


class Vector(Endgame):
    solver=staticmethod(lambda law,t:certify(law,t,live,vector))


def make(u,c,limit):
    return Vector(c,limit)


ARMS={"fast":None,"v66":Vector}
