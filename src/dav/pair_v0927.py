"""Affordable labeled sets and exact finite-horizon conditional verification."""
from functools import lru_cache
from itertools import combinations
from types import SimpleNamespace
import numpy as np
from .pair_moments import two


def spectrum(m):
    # Candidate index i maps to bit i, including after posterior updates.
    axes=m.law.axes
    cols=len(m.d)+1
    active=[v for v in axes if v in m.vs]
    omit=tuple(i for i,v in enumerate(axes) if v not in m.vs)
    t=np.column_stack((m.w,m.law.mass)).reshape((2,)*len(axes)+(cols,))
    t=t.sum(axis=omit).transpose([active.index(v) for v in m.vs[::-1]]+[m.n])
    t=t.reshape(-1,cols).copy()
    for i,v in enumerate(m.vs):
        a=m.s.graph.versions[v]
        p,q=1.-a.verifier_specificity,a.verifier_sensitivity
        b=t.reshape(-1,2,1<<i,cols)
        x,y=b[:,0],b[:,1]
        z=(1-2*p)*x+(1-2*q)*y
        x+=y
        y[:]=z
    return t


@lru_cache(maxsize=64)
def layout(cost,budget,depth):
    n=len(cost)
    layers=[]
    prev={}
    for d in range(1,min(n,depth)+1):
        sets=[s for s in combinations(range(n),d) if sum(cost[i] for i in s)<=budget]
        if not sets:
            break
        ids=np.array(sets,dtype=int)
        bits=np.arange(1<<d)[:,None]>>np.arange(d)&1
        masks=(1<<ids)@bits.T
        h=(1.-2*((bits@bits.T)&1))/(1<<d)
        edges=[]
        if d>1:
            for j in range(d):
                parent=[prev[s[:j]+s[j+1:]] for s in sets]
                edges.append((np.array(parent),ids[:,j]))
        layers.append(SimpleNamespace(ids=ids,masks=masks,h=h,edges=edges))
        prev={s:i for i,s in enumerate(sets)}
    return layers


def levels(m,depth):
    return layout(tuple(m.cost.tolist()),m.s.budgets.verification_remaining,depth)


def promote(m,base,mass,child,edges):
    # Remove each possible last probe. Labels are summed before maximization.
    for j,(parent,probe) in enumerate(edges):
        val=child.reshape(len(child),-1,2,1<<j).sum(2).reshape(len(child),-1)
        np.maximum.at(base,parent,val-mass[parent]*m.fee[probe,None])


def values(m,t,layers):
    child=None
    for i in reversed(range(len(layers))):
        a=layers[i]
        cells=a.h@t[a.masks]
        best=cells[:,:,:-1].max(axis=2)
        if child is not None:
            promote(m,best,cells[:,:,-1],child,layers[i+1].edges)
        child=best
    return child.sum(1)-m.fee


def size(layers):
    return sum(a.masks.size for a in layers)


def solve(m,depth):
    if m.total==0 or depth<2:
        return m.v1
    a=levels(m,depth)
    result=m.best(values(m,spectrum(m),a))
    m.pairs=m.total
    m.meta.update(states=size(a),triples=len(a[2].ids) if len(a)>2 else 0)
    return result


def third(m):
    return solve(m,3)


def audit(r):
    a,b=[r["arms"][u]["trace"][0] for u in ("two","third")]
    assert b["gain"]>=a["gain"]-1e-8
    r["arms"]["third"].update(root_delta=b["gain"]-a["gain"],
                              root_better=int(b["gain"]>a["gain"]+1e-8))


ARMS={"fast":None,"two":two,"third":third}
EXTRA=("states","triples")
