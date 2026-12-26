"""One intervening observation, chosen after the first transaction outcome."""
from copy import copy
from types import SimpleNamespace
import numpy as np
from . import stability31 as stable
from .pair_moments import loss_grid
from .pair_v0927 import spectrum,levels,promote,size
from .pair_v0930 import ContinuationLaw
from .rollback_menu import RollbackMenu


class ReviewLaw(ContinuationLaw):
    """Keep a fresh source label jointly with its transaction's target loss."""
    def __init__(self,s,c,vs,sources):
        self.fresh={}
        super().__init__(s,c,vs,sources)

    def observe_success(self,i,t,new,axes,q,remove):
        a=t.candidate
        spec=a.graph.versions[new]
        if spec.verify_cost>a.budgets.verification_remaining:
            return
        shape=[1]*len(axes)
        shape[axes.index(new)]=2
        r=np.array([1-spec.verifier_specificity,spec.verifier_sensitivity]).reshape(shape)
        def expected(joint):
            num=joint.sum(axis=remove).reshape(-1)
            return np.divide(num,self.mass,out=np.zeros_like(num),where=self.mass>0)
        prob=expected(q*r)
        dy=prob*self.old-expected(q*r*loss_grid(a,self.c,axes))
        # Repeating the source was dominated before obtaining fresh evidence.
        op=SimpleNamespace(version_id=new,p_commit=1.,candidate=a)
        retry=list(RollbackMenu(None,a,[op]).prices(a.budgets.recovery_remaining,
                                                    a.recovery_results))
        self.fresh[i]=(t.p_commit,spec.verify_cost,prob,dy,retry)


def max_zero(q):
    return np.maximum(0.,q.max(axis=1))


def prepare(m,mode):
    law=m.law
    parts=[law.g,law.delta]
    info=[]
    offset=2*len(m.d)
    existing={i:(j,sub,p,c) for i,ok,_,j,sub,p,c in law.continuations if ok}
    if mode!="back":
        for i,(weight,cost,r,dy,retry) in law.fresh.items():
            if cost>m.s.budgets.verification_remaining:
                continue
            rows=list(zip(*existing[i])) if i in existing else []
            if retry:
                _,p,spent=retry[0]
                rows.append((i,i,p,law.c.lambda_r*spent))
            if not rows:
                continue
            j,sub,p,c=map(np.asarray,zip(*rows))
            # F_v(e)=p_v[r(e)D_v(e)-I_cover D_u^fail(e)]-r(e)c_v.
            f=(r[:,None]*law.delta[:,j]-dy[:,None]*(sub==i))*p-r[:,None]*c
            parts.append(f)
            info.append((i,weight,cost,j,sub,p,c,slice(offset,offset+len(j))))
            offset+=len(j)
    return np.column_stack(parts),info


def tables(m,parts,layers):
    """Stack the empty cell and all prefix label cells. Bit 1 is fail."""
    w=m.law.mass[:,None]*parts
    root=np.r_[w.sum(0),1.][None,:]
    if not layers:
        return root,[slice(0,1)],np.array([m.s.budgets.verification_remaining])
    view=copy(m)
    view.w=w
    view.d=root[0,:-1]
    t=spectrum(view)
    rows=[root]
    ranges=[slice(0,1)]
    budget=m.s.budgets.verification_remaining
    balance=[np.array([budget])]
    start=1
    for a in layers:
        rows.append((a.h@t[a.masks]).reshape(-1,t.shape[1]))
        ranges.append(slice(start,start+a.masks.size))
        start+=a.masks.size
        balance.append(np.repeat(budget-m.cost[a.ids].sum(1),a.masks.shape[1]))
    return np.concatenate(rows),ranges,np.concatenate(balance)


def edges(m,layers,ranges):
    """Indices for a *single* additional affordable old-version test."""
    result=[]
    for d,a in enumerate(layers,1):
        idx=np.arange(ranges[d].start,ranges[d].stop)
        if d==1:
            result.append((np.zeros(m.n,dtype=int),idx[::2],idx[1::2],m.fee))
        else:
            for j,(parent,v) in enumerate(a.edges):
                child=idx.reshape(len(parent),-1,2,1<<j)
                width=1<<(d-1)
                row=ranges[d-1].start+parent[:,None]*width+np.arange(width)
                result.append((row.ravel(),child[:,:,0,:].ravel(),child[:,:,1,:].ravel(),
                               np.repeat(m.fee[v],width)))
    return tuple(np.concatenate(c) for c in zip(*result))


def solve_prefix(m,terminal,mass,layers,ranges):
    if not layers:
        return terminal[0]
    child=None
    for d in range(len(layers),0,-1):
        shape=layers[d-1].masks.shape
        current=terminal[ranges[d]].max(1).reshape(shape)
        if child is not None:
            promote(m,current,mass[ranges[d]].reshape(shape),child,layers[d].edges)
        child=current
    return np.r_[terminal[0],child.sum(1)-m.fee]


def vectors(m,mode):
    if mode not in ("fresh","back","check"):
        raise ValueError("unknown review menu")
    layers=levels(m,m.n)
    parts,info=prepare(m,mode)
    cells,ranges,remaining=tables(m,parts,layers)
    n=len(m.d)
    mass=cells[:,-1]
    base=cells[:,:n]
    delta=cells[:,n:2*n]
    old=m.law.extend(np.column_stack((cells[:,:2*n],mass)),"both")
    reviewed=old.copy()
    for i,w,cost,j,sub,p,c,span in info:
        direct=p*(delta[:,j]-delta[:,sub])-mass[:,None]*c
        fail=cells[:,span]
        paid=max_zero(fail)+max_zero(direct-fail)-mass*m.law.c.lambda_v*cost
        extra=np.maximum(0.,paid-max_zero(direct))
        reviewed[:,i]+=w*np.where(remaining>=cost,extra,0.)
    if mode!="fresh" and layers:
        parent,y0,y1,fee=edges(m,layers,ranges)
        for i,committed,w,j,sub,p,c in m.law.continuations:
            if committed:
                continue
            raw=max_zero(p*delta[:,j]-mass[:,None]*c)
            best=raw.copy()
            # Never read from best on the right: that would buy more tests.
            np.maximum.at(best,parent,raw[y0]+raw[y1]-mass[parent]*fee)
            reviewed[:,i]+=w*(best-raw)
    m.pairs=m.total
    m.meta.update(states=size(layers),direct=float(reviewed[0].max()-old[0].max()))
    return tuple(solve_prefix(m,x,mass,layers,ranges) for x in (base,old,reviewed))


class Review(stable.Stable):
    law_class=ReviewLaw

    def __init__(self,c,limit,mode,cap):
        self.mode=mode
        super().__init__(c,limit,cap)

    def policy(self,m):
        old,plain,q=vectors(m,self.mode)
        if np.any(plain>q+1e-8):
            raise ArithmeticError("lost a direct continuation")
        k,j=stable.winner(plain),stable.winner(q)
        m.meta.update(r2=list(stable.action(m,plain,k)[1:]),r2gain=float(plain[k]),
                      check=float(q[j]-plain[k]),regret=float(q[j]-q[k]),
                      changed=int(j!=k),positive=int(q[j]>plain[k]+1e-8))
        return stable.select(m,old,q,self.allowance)


ARMS={"fast":None,"both":stable.r2.decide,"stable":stable.Stable,
      "fresh":Review,"back":Review,"check":Review,"joint":Review}
EXTRA=stable.EXTRA+("changed","positive")


def make(u,c,limit):
    if u in ("both","stable"):
        return stable.make(u,c,limit)
    return Review(c,limit,"check" if u=="joint" else u,
                  stable.BUDGET if u=="joint" else None)


def audit(rec):
    arms=rec["arms"]
    stable.common(arms)
    stable.audit_pair(arms,"stable","both",stable.BUDGET)
    stable.audit_pair(arms,"joint","check",stable.BUDGET)
    for u in ("fresh","back","check","joint"):
        a=arms[u]
        for t,b in zip(a["trace"],arms["both"]["trace"]):
            assert t["r2"]==b["plan"] and abs(t["r2gain"]-b["gain"])<1e-8
            assert t["spent"]==b["spent"]
            if t["plan"]!=b["plan"]:
                break
        for k in ("check","regret","positive","changed","direct"):
            a["root_"+k]=a["trace"][0][k]
    assert arms["check"]["root_check"]+1e-8>=max(arms[x]["root_check"] for x in ("fresh","back"))
