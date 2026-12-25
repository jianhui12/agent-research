"""A conditional free-revelation envelope for the next executable action."""
import numpy as np
from .pair_v0927 import spectrum,levels,promote,values,size
from .pair_v0928 import horizon


def walsh(t):
    x=t.reshape(len(t),-1).copy()
    step=1
    while step<len(x):
        b=x.reshape(-1,2,step,x.shape[1])
        d=b[:,0]-b[:,1]
        b[:,0]+=b[:,1]
        b[:,1]=d
        step*=2
    return x


def envelope(m,t,layers,depth=2):
    # Transform back from signed source coefficients to complete label cells.
    # Choose a source in each cell, then compress this scalar table again.
    if not 1<=depth<len(layers):
        raise ValueError('frontier must have a deeper layer')
    maxcell=walsh(t[:,:-1]).max(1)/len(t)
    free=walsh(maxcell)
    low=high=None
    for d in range(depth,0,-1):
        a=layers[d-1]
        cells=a.h@t[a.masks]
        mass=cells[:,:,-1]
        lo=cells[:,:,:-1].max(2)
        hi=lo.copy()
        if d==depth:
            minimum=np.full(len(lo),np.inf)
            for parent,probe in layers[d].edges:
                np.minimum.at(minimum,parent,m.fee[probe])
            active=np.isfinite(minimum)
            reveal=(a.h@free[a.masks])[:,:,0]
            hi[active]=np.maximum(hi[active],reveal[active]-mass[active]*minimum[active,None])
        else:
            promote(m,lo,mass,low,layers[d].edges)
            promote(m,hi,mass,high,layers[d].edges)
        low,high=lo,hi
    return low.sum(1)-m.fee,high.sum(1)-m.fee


def certified(m):
    if not m.total:
        return m.v1
    a=levels(m,m.n)
    t=spectrum(m)
    m.pairs=m.total
    if len(a)>2:
        lo,hi=envelope(m,t,a)
        L,H=np.r_[m.d,lo],np.r_[m.d,hi]
        assert np.all(L<=H+1e-8)
        winner=int(np.argmax(L.round(11)))
        margin=float(L[winner]-np.delete(H,winner).max())
        m.meta.update(attempts=1,margin=margin,states=size(a[:2]),joint_cells=len(t))
        if margin>1e-8:
            m.meta.update(proved=1,gap=float(max(H[winner]-L[winner],0)))
            return m.best(lo)
    m.meta['states']=m.meta.get('states',0)+size(a)
    return m.best(values(m,t,a))


def audit(r):
    a,b=[r['arms'][u] for u in ('all','proof')]
    assert all(a[k]==b[k] for k in ('j','spent','decisions','failed','wide_cost','harm'))
    for x,y in zip(a['trace'],b['trace']):
        assert x['plan']==y['plan'] and x['spent']==y['spent']
        assert y['gain']-1e-8<=x['gain']<=y['gain']+y.get('gap',0)+1e-8


ARMS={'fast':None,'all':horizon,'proof':certified}
EXTRA=('states','attempts','proved','gap','joint_cells')
