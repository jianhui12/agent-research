"""First-conflict tail certificates for positive-price transactional DAV."""
from copy import copy
from heapq import heapify
from functools import lru_cache
import numpy as np
from . import pair_v0934 as prev
from .pair_v0933 import select as base_select
from .pair_v0934 import EPS,base,prior,stable
from .pair_moments import joint,loss_grid,Menu
from .joint_actions import recovery_candidates,recovery_source_cost
from .policy import feasible_candidates
from .exact_belief import count_eliminations,ExactLimitExceeded

BETA=.10

def tail(h,s):
    """Worst BETA probability mass, including partial atoms."""
    return float(np.diff(np.r_[0.,h])@np.minimum(1.,np.clip(s,0.,1.)/BETA))

def survival(h,loss,prob):
    return (np.asarray(loss).reshape(-1,1)>=h).T@np.asarray(prob).reshape(-1)

def finish(s,c,h):
    ids={s.current_version_id(t.logical_node_id) for t in c.targets}
    axes,p=joint(s,s.observations,ids)
    x=loss_grid(s,c,axes)
    return float((p*x).sum()),survival(h,x,p)

class MaskLaw(prior.ReviewLaw):
    """Reuse the joint already computed for each successful transaction."""
    def __init__(self,*args):
        self.tables={}
        super().__init__(*args)
        self.origin=self.mass

    def observe_success(self,i,t,new,axes,q,remove):
        super().observe_success(i,t,new,axes,q,remove)
        self.tables[i]=(axes,q,remove)

    def targets(self,m,u,t):
        # The hidden mask is integrated out. No sampled truth enters this code.
        if t.current_version_id(m.s.graph.versions[u].node_id)==u:
            axes=self.axes
            q=self.mass.reshape((2,)*len(axes))
        else:
            axes,q,remove=self.tables[self.sources.index(u)]
            ratio=np.divide(self.mass,self.origin,out=np.zeros_like(self.mass),where=self.origin>0)
            q=q*ratio.reshape(tuple(1 if i in remove else 2 for i in range(len(axes))))
        keep=[axes.index(t.current_version_id(v.logical_node_id)) for v in self.c.targets]
        rest=[i for i in range(len(axes)) if i not in keep]
        prob=q.transpose(keep+rest).reshape(1<<len(keep),-1).sum(1)
        if abs(prob.sum()-1)>EPS:
            raise ArithmeticError("target mask mass")
        return prob

@lru_cache(maxsize=128)
def grid(weights):
    n=len(weights)
    if not 0<n<=10 or min(weights)<=0:
        raise ValueError("expected one to ten positive target weights")
    # First target = high bit, as in MaskLaw.targets.
    vals=np.zeros(1<<n)
    for i,w in enumerate(weights):
        vals+=w*((np.arange(len(vals))>>(n-1-i))&1)
    return vals,np.unique(vals)[1:]

def options(s,c):
    src=recovery_candidates(s)
    groups=prev.scopes(s,src)
    ids=[s.current_version_id(t.logical_node_id) for t in c.targets]
    op={}
    for u,nodes in groups.items():
        b=sum(1<<i for i,t in enumerate(reversed(ids)) if t in nodes)
        if not b:
            continue
        fee=recovery_source_cost(s,u)+sum(s.graph.versions[v].recompute_cost for v in nodes if v!=u)
        if fee<=s.budgets.recovery_remaining+EPS:
            op[b]=min(op.get(b,fee),fee)
    return tuple(sorted(op.items()))

@lru_cache(maxsize=512)
def reach(weights,ops,budget,price):
    """Clairvoyant relaxation over unions. Failures and label charges omitted."""
    best={0:0.}
    for mask,fee in ops:
        for b,c in tuple(best.items()):
            total=fee+c
            if total<=budget+EPS and total<best.get(mask|b,float("inf")):
                best[mask|b]=total
    vals,h=grid(weights)
    x=np.arange(len(vals))
    lo,hi,paid=vals.copy(),vals.copy(),vals.copy()
    for mask,cost in best.items():
        y=vals[x&~mask]
        lo=np.minimum(lo,y)
        hi=np.maximum(hi,vals[x|mask])
        paid=np.minimum(paid,y+price*cost)
    return paid,(lo[:,None]>=h).T,(hi[:,None]>=h).T

class Branch(prev.Tail):
    def __init__(self,m,i,q,smart):
        self.smart=smart
        self.weights=tuple(t.error_loss for t in m.law.c.targets)
        self.vals,self.h=grid(self.weights)
        self.done=np.zeros(len(self.h))
        self.lo_s=self.done.copy()
        self.hi_s=np.ones_like(self.done)
        self.band={}
        self.labels=self.positive=0
        super().__init__(m,i,q)

    def recover(self,s,u,weight):
        start=self.number
        super().recover(s,u,weight)
        for _,seq,t,z,_ in self.work:
            if seq<=start:
                continue
            lo=np.zeros_like(self.done)
            hi=np.ones_like(lo)
            if self.smart:
                prob=self.menu.law.targets(self.menu,u,t)
                if abs(self.vals@prob-z)>1e-7:
                    raise ArithmeticError("posterior value")
                paid,a,b=reach(self.weights,options(t,self.c),t.budgets.recovery_remaining,self.c.lambda_r)
                value=float(paid@prob)
                lo=a@prob
                hi=np.minimum(b@prob,z/self.h)
                if t.budgets.verification_remaining>=min(t.graph.versions[v.current_version_id].verify_cost
                                                          for v in t.graph.logical_nodes.values()):
                    self.labels+=1
                    self.positive+=int(value>EPS)
                depth,j,f,stop=self.pending[seq]
                self.pending[seq]=(depth,max(j,value-1e-11),max(f,float(lo[0])-1e-11),stop)
            self.band[seq]=(lo,hi)

    def record(self,w,loss,surv):
        self.end+=w*loss
        self.bad+=w*float(surv[0])
        self.done+=w*surv

    def apply(self,m,w):
        # Same fixed check continuation as v0.9.32, retaining the terminal law.
        _,_,q=prior.vectors(m,"check")
        _,kind,v=stable.action(m,q,stable.winner(q))
        if kind=="stop":
            self.record(w,m.loss,survival(self.h,m.law.old,m.law.mass))
        elif kind=="recover":
            self.menu=m
            self.recover(m.s,v,w)
            self.menu=None
        else:
            p=float(m.prob[m.vs.index(v)])
            self.cash+=w*self.c.lambda_v*m.s.graph.versions[v].verify_cost
            for a,y in ((p,"fail"),(1-p,"pass")):
                if a<=0:
                    continue
                t=m.s.fork()
                t.record_verification(v,y)
                law=copy(m.law)
                law.observe(v,y)
                self.apply(Menu(t,law,feasible_candidates(t)),w*a)

    def snapshot(self):
        l,u,f,g=super().bounds()
        a,b=self.done.copy(),self.done.copy()
        for neg,seq,*_ in self.work:
            x,y=self.band[seq]
            a-=neg*x
            b-=neg*y
        self.lo_s=np.maximum(a,self.lo_s)
        self.hi_s=np.minimum(b,self.hi_s)
        self.lo_s[0]=max(self.lo_s[0],f)
        self.hi_s[0]=min(self.hi_s[0],g)
        self.lo_s=np.maximum.accumulate(self.lo_s[::-1])[::-1]
        self.hi_s=np.minimum.accumulate(self.hi_s)
        if np.any(self.lo_s>self.hi_s+EPS):
            raise ArithmeticError("empty survival interval")
        self.lo_s=np.minimum(self.lo_s,self.hi_s)
        return [l,u,float(self.lo_s[0]),float(self.hi_s[0]),
                tail(self.h,self.lo_s),tail(self.h,self.hi_s),
                self.lo_s.tolist(),self.hi_s.tolist()]

def select(rows):
    # Bound on removable contribution at unsaturated tail thresholds per unit work.
    def key(i,r,l):
        neg,seq,_,_,work=r.work[l]
        a,b=r.band[seq]
        height=np.minimum(np.maximum(0.,BETA-r.lo_s),-neg*(b-a))
        return (-float(np.diff(np.r_[0.,r.h])@height)/work,neg,i,seq)
    return min(((i,l) for i,r in enumerate(rows) for l in range(len(r.work))),
               key=lambda j:key(j[0],rows[j[0]],j[1]))

def resolve(engine,m,q,k,j):
    mode=engine.mode
    before=engine.used
    limit=engine.limit-base.reserve(m.s)
    reach.cache_clear()
    rows=[Branch(m,i,q,mode!="naive") for i in (k,j)]
    chosen=j
    level=closed=opened=guided=0
    m.meta.update(abstain=1,reason="budget")
    try:
        with count_eliminations(engine.charge):
            while True:
                a,b=[r.snapshot() for r in rows]
                lo,hi=a[0]-b[1],a[1]-b[0]
                flo,fhi=b[2]-a[3],b[3]-a[2]
                tl,th=a[4]-b[5],a[5]-b[4]
                m.meta.update(bounds=[lo,hi,flo,fhi],tail_gap=[tl,th],
                              risk=[a[4:6],b[4:6]],survival=[a[6:],b[6:]])
                if engine.observe is not None:
                    engine.observe(a,b)
                dual=hi< -EPS and flo>EPS
                if dual and th<=EPS:
                    m.meta.update(abstain=0,saved=-hi,safer=flo,reason="certified")
                    chosen=k
                    break
                if tl>EPS or lo>=EPS or fhi< -EPS or not any(r.work for r in rows):
                    m.meta.update(abstain=0,reason="tail" if tl>EPS else "other")
                    break
                if mode=="tail" and dual:
                    i,l=select(rows)
                    guided+=1
                else:
                    i,l=base_select(rows,"rate",hi,-flo)
                r=rows[i]
                neg,seq,s,z,_=r.work[l]
                depth,_,_,stop=r.pending[seq]
                need=1 if stop else 1+len(recovery_candidates(s))
                if engine.used+need>limit:
                    break
                if stop:
                    loss,surv=finish(s,engine.c,r.h)
                    if abs(loss-z)>1e-7:
                        raise ArithmeticError("terminal loss")
                    r.record(-neg,loss,surv)
                    closed+=1
                else:
                    src=recovery_candidates(s)
                    vs=feasible_candidates(s) if src else []
                    child=Menu(s,engine.law_class(s,engine.c,vs,src),vs)
                    if abs(child.loss-z)>1e-7:
                        raise ArithmeticError("posterior mismatch")
                    m.law.width=max(m.law.width,child.law.width)
                r.work.pop(l)
                heapify(r.work)
                r.open+=neg
                del r.pending[seq],r.band[seq]
                if not stop:
                    opened+=1
                    r.level=depth+1
                    level=max(level,depth+1)
                    r.apply(child,-neg)
    except ExactLimitExceeded:
        return j
    finally:
        m.meta.update(extra=engine.used-before,closed=closed,expanded=opened,guided=guided,
                      proved=sum(x.certified for x in rows),level=level,
                      v_open=sum(x.labels for x in rows),v_bound=sum(x.positive for x in rows))
    return chosen

class Sensitive(base.Corrected):
    def __init__(self,c,limit,mode,observe=None):
        if mode not in ("naive","cover","tail"):
            raise ValueError(mode)
        self.observe=observe
        if mode!="naive":
            self.law_class=MaskLaw
        super().__init__(c,limit,mode)

    def policy(self,m):
        _,plain,q=prior.vectors(m,"check")
        j=stable.winner(q)
        k=stable.winner(plain)
        chosen=j
        m.meta.update(proposal=list(stable.action(m,q,j)[1:]),
                      original=list(stable.action(m,plain,k)[1:]))
        if not self.fired and 0<j<len(m.d) and 0<k<len(m.d) and j!=k:
            self.fired=True
            m.meta.update(conflict=1,local=float(q[j]-q[k]))
            chosen=resolve(self,m,q,k,j)
            m.meta.update(retain=int(chosen==k))
        return stable.action(m,q,chosen)


ARMS={"fast":None,"check":prior.Review,"step":base.Corrected,"early":prev.Adaptive,
      "naive":Sensitive,"cover":Sensitive,"tail":Sensitive}
EXTRA=prev.EXTRA+("guided","v_open","v_bound")

def make(u,c,limit):
    if u in ("naive","cover","tail"):
        return Sensitive(c,limit,u)
    return prev.make(u,c,limit)

def audit(rec):
    arms=rec["arms"]
    stable.common(arms)
    for u in ("step","early","naive","cover","tail"):
        a=arms[u]
        assert 0<=a["retain"]<=a["conflict"]==arms["early"]["conflict"]<=1
        assert 0<=a["extra"]<=a["spent"] and a["closed"]<=a["proved"]
        if u!="step" and a["retain"]:
            assert min(a["safer"],a["saved"])>EPS and not a["abstain"]
        for t,b in zip(a["trace"],arms["check"]["trace"]):
            assert t["proposal"]==b["plan"] and abs(t["loss"]-b["loss"])<1e-7
            if t["plan"]!=b["plan"]:
                assert t["retain"] and t["plan"]==t["original"]
                if u in ("naive","cover","tail"):
                    assert t["tail_gap"][1]<=EPS and t["reason"]=="certified"
                break
        if not a["retain"]:
            assert [t["plan"] for t in a["trace"]]==[t["plan"] for t in arms["check"]["trace"]]
            assert a["j"]==arms["check"]["j"]
