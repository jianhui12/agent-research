"""Offline enumeration only. Integrate terminal masks before taking the worst decile."""
import numpy as np
from .source_audit32 import edges,snapshot,action,winner
from .pair_moments import joint,loss_grid

def worst(support,p):
    assert abs(sum(p)-1.)<1e-8 and min(p)>=-1e-10
    rest=.1
    total=0.
    for x,v in sorted(zip(support,p),reverse=True):
        take=min(rest,v)
        total+=take*x
        rest-=take
    return float(10*total)

def exact(s,c,u):
    # Separate code path from interval propagation and mask relaxation.
    support=np.array([0.])
    for t in c.targets:
        support=np.unique(np.r_[support,support+t.error_loss])
    hist=np.zeros_like(support)
    visited=0
    cash=0.
    def walk(t,prob,kind,v):
        nonlocal visited,cash
        if kind=="stop":
            ids={t.current_version_id(y.logical_node_id) for y in c.targets}
            axes,p=joint(t,t.observations,ids)
            x=loss_grid(t,c,axes)
            np.add.at(hist,np.searchsorted(support,x.ravel()),prob*p.ravel())
            return
        for w,child,fee,_ in edges(t,c,kind,v):
            visited+=1
            cash+=prob*w*fee
            m,_,q=snapshot(child,c)
            _,k,a=action(m,q,winner(q))
            walk(child,prob*w,k,a)
    walk(s,1.,"recover",u)
    return dict(support=support.tolist(),prob=hist.tolist(),j=float(cash+hist@support),
                fail=float(hist[1:].sum()),risk=worst(support,hist),states=visited,
                severe=float(hist[support>max(t.error_loss for t in c.targets)].sum()),
                survival=hist[::-1].cumsum()[::-1][1:].tolist())

def validate(v,e):
    assert v[0]-1e-8<=e["j"]<=v[1]+1e-8
    assert v[2]-1e-8<=e["fail"]<=v[3]+1e-8
    if len(v)>4:
        assert v[4]-1e-8<=e["risk"]<=v[5]+1e-8
        assert len(e["survival"])==len(v[6])==len(v[7])
        for x,a,b in zip(e["survival"],v[6],v[7]):
            assert a-1e-8<=x<=b+1e-8
