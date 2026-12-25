import numpy as np
from .pair_moments import two
from .pair_v0923 import same


def contract(m):
    axes=m.law.axes
    omit=tuple(i for i,v in enumerate(axes) if v not in m.vs)
    A=len(m.d)
    R=m.w.reshape((2,)*len(axes)+(A,)).sum(axis=omit).reshape(-1,A)
    U=np.empty((0,len(R),A))
    table=np.zeros((m.n,m.n,A))
    seen=[]
    for v in axes:
        if v not in m.vs:
            continue
        i=m.vs.index(v)
        a=m.s.graph.versions[v]
        l,h=1.-a.verifier_specificity,a.verifier_sensitivity
        k=len(R)//2
        if seen:
            T=l*m.x[seen]+(h-l)*U[:,k:].sum(axis=1)
            table[i,seen]=table[seen,i]=T
        U=np.concatenate((U[:,:k]+U[:,k:],(l*R[:k]+h*R[k:])[None]),axis=0)
        R=R[:k]+R[k:]
        seen.append(i)
    return table


def scan(m):
    if not m.total:
        return m.v1
    i,j=np.where(np.triu(m.allowed,1))
    ff=contract(m)[i,j]
    m.pairs=len(i)
    m.meta['extra_pairs']=m.n*(m.n-1)//2-m.total
    v=m.branch.copy()
    m.refine(i,j,ff,v)
    return m.best(v.sum(1)-m.fee)


def audit(r):
    same(r,'two','scan')


EXTRA=('extra_pairs',)
ARMS={"fast":None,"two":two,"scan":scan}
