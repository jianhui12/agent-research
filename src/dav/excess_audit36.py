"""Distributional diagnostics only. No accesses from the online policy."""
import numpy as np
from .pair_v0935 import EPS
from .pair_v0936 import ETA
from .tail_exact35 import validate
from .source_audit32 import edges,snapshot,action,winner
from .pair_moments import joint,loss_grid
from .tail_exact35 import worst

def premium(law):
    h=np.asarray(law['support'])
    return np.maximum(h[None,:]-h[:-1,None],0.)@law["prob"]

def curve(law):
    x=np.array(law["support"][::-1])
    p=np.array(law["prob"][::-1])
    return np.r_[0.,p.cumsum()],np.r_[0.,(x*p).cumsum()]

def mix_gap(old,new,q,beta=.1):
    """Largest difference of unnormalised worst-u areas for q or larger."""
    if not 0<=q<=1 or not 0<beta<1:
        raise ValueError("invalid probability")
    l,r=(max(0.,1-(1-beta)/q),min(1.,beta/q)) if q else (0.,1.)
    a,b=curve(old)
    c,d=curve(new)
    u=np.clip(np.r_[l,r,a,c],l,r)
    return float(np.max(np.interp(u,a,b)-np.interp(u,c,d)))

def reference(a,b):
    assert a["support"]==b["support"]
    g=a["j"]-b["j"]
    f=b["fail"]-a["fail"]
    order=premium(a)-premium(b)
    point=np.array(a["survival"])-b["survival"]
    dual=g< -EPS and f>EPS
    safe=dual and bool(order.max()<=ETA)
    mix=[mix_gap(a,b,q) for q in (0.,.05,.5,.75,1.)]
    assert abs(mix[0]-max(0.,float(order.max())))<1e-7
    return dict(old=a,new=b,g=g,f=f,dual=dual,eligible=safe,
                fosd=dual and bool(point.max()<=ETA/a["support"][-1]),
                cv=dual and a["risk"]<=b["risk"]+EPS,
                excess=order.tolist(),surv=point.tolist(),mix=mix)

def check(v,law):
    validate(v,law)
    if len(v)>8:
        val=premium(law)
        assert np.all(np.array(v[8])<=val+EPS) and np.all(np.array(v[9])>=val-EPS)

def forced(s,c,kind,u):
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
    walk(s,1.,kind,u)
    return dict(support=support.tolist(),prob=hist.tolist(),j=float(cash+hist@support),
                fail=float(hist[1:].sum()),risk=worst(support,hist),states=visited,
                severe=float(hist[support>max(t.error_loss for t in c.targets)].sum()),
                survival=hist[::-1].cumsum()[::-1][1:].tolist())
