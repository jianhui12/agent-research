"""Distinct-source signed upper bound on a conditional second probe."""
import numpy as np
from .pair_moments import two


def different(a,b):
    # max_{u != v} a_u + b_v. Last axis includes STOP.
    if a.shape[-1]<2:
        return np.full(a.shape[:-1],-np.inf)
    ia=a.argmax(-1)
    ib=b.argmax(-1)
    x=a.max(-1)
    y=b.max(-1)
    return np.where(ia!=ib,x+y,np.maximum(x+np.partition(b,-2,axis=-1)[...,-2],
                                         y+np.partition(a,-2,axis=-1)[...,-2]))


def upper(m,i,j):
    # positive and negative parts are taken before summing hidden states
    P=np.maximum(m.w,0.)
    X=m.f.T@P
    P=np.stack([X,P.sum(0)-X],axis=1)[i]
    N=P-m.side[i]
    a=m.f.min(0)[j,None,None]
    b=m.f.max(0)[j,None,None]
    best=different(b*P-a*N,(1-a)*P-(1-b)*N)
    return np.maximum(m.branch[i],best)-m.b[i]*m.fee[j,None]


def prune(m):
    i,j=np.where(np.triu(m.allowed,1))
    if not len(i):
        return m.v1
    u,v=np.r_[i,j],np.r_[j,i]
    keep=np.any(upper(m,u,v)>=m.branch[u]-1e-10,axis=1)
    keep=keep[:len(i)]|keep[len(i):]
    i,j=i[keep],j[keep]
    vals=m.branch.copy()
    m.refine(i,j,m.moment(i,j),vals)
    return m.best(vals.sum(1)-m.fee)


def same(r,a,b):
    x,y=(r['arms'][k]['trace'] for k in (a,b))
    assert len(x)==len(y)
    for t,s in zip(x,y):
        assert t['plan']==s['plan'] and abs(t['gain']-s['gain'])<1e-8
        assert t['spent']==s['spent']


def audit(r):
    same(r,'two','bound')


ARMS={"fast":None,"two":two,"bound":prune}
