"""One certified same-version timing intervention, then the original check policy."""
from copy import copy
from heapq import heapify
import numpy as np
from . import pair_v0936 as prev
from .pair_v0936 import (OrderBranch,EPS,ETA,base,prior,stable,MaskLaw,reach,gaps,
    Menu,recovery_candidates,feasible_candidates,count_eliminations,ExactLimitExceeded)
from .transport37 import Kernels,TransportLaw

MODES=("freeze","local","limited","open","guard","priced")
EXTRA=prev.EXTRA+("timing","switched","direct_now","verify_now","kernels","hits","interrupted")
MAX_EXPANSIONS=384

def alternative(m,q,j):
    # Compare observable recommendations, not observed actions of other arms.
    _,kind,u=stable.action(m,q,j)
    if {kind,m.v1[1]}!={"recover","verify"} or u!=m.v1[2]:
        return None
    return m.law.sources.index(u) if kind=="verify" else len(m.d)+m.vs.index(u)

def gate(mode,c,jhi,flo,ehi,whi):
    if not (jhi< -EPS and flo>EPS and ehi<=ETA):
        return False
    if mode=="open":
        return True
    if mode=="guard":
        return whi<=ETA
    if mode not in ("limited","priced"):
        raise ValueError(mode)
    return whi<=1+ETA and jhi+c.lambda_r*max(0.,whi)< -EPS

class TimingBranch(OrderBranch):
    def __init__(self,m,i,q,cache):
        _,kind,u=stable.action(m,q,i)
        self.first=kind=="verify"
        self.cache=cache
        self.parent={}
        self.wide=0.
        self.wide_hi=m.s.budgets.recovery_remaining
        # Conditional.__init__ needs a source slot even on the forced verify side.
        idx=m.law.sources.index(u)
        cost=q.copy()
        cost[idx]=q[i]
        super().__init__(m,idx,cost,"sharp")

    def _account_outcome(self,w,e):
        if e.transaction_status=="rolled_back" and len(e.affected)>=2:
            self.wide+=w*e.recovery_spent

    def recover(self,s,u,weight):
        if self.first:
            self.first=False
            m=self.menu
            p=float(m.prob[m.vs.index(u)])
            self.cash+=weight*self.c.lambda_v*s.graph.versions[u].verify_cost
            for prob,y in ((p,"fail"),(1-p,"pass")):
                if prob<=0:
                    continue
                t=s.fork()
                t.record_verification(u,y)
                law=copy(m.law)
                law.observe(u,y)
                self.apply(Menu(t,law,feasible_candidates(t)),weight*prob)
            return
        before=self.number
        law=self.menu.law
        super().recover(s,u,weight)
        if self.cache is not None:
            for _,seq,*_ in self.work:
                if seq>before:
                    self.parent[seq]=law

    def snapshot(self):
        v=super().snapshot()
        rem=sum(-neg*min(t.budgets.recovery_remaining,z/self.c.lambda_r)
                for neg,seq,t,z,_ in self.work)
        # W excludes successful transaction costs. E[L] >= lower excess at t=0.
        joint=max(0.,v[1]-self.cash-v[8][0]+EPS)/self.c.lambda_r
        self.wide_hi=min(self.wide_hi,self.wide+min(rem,joint))
        if self.wide_hi<self.wide-EPS:
            raise ArithmeticError("wide interval")
        return v+[self.wide,max(self.wide,self.wide_hi)]

    def expand(self,k):
        neg,seq,s,z,_=self.work[k]
        depth,_,_,stop=self.pending[seq]
        assert not stop
        src=recovery_candidates(s)
        vs=feasible_candidates(s) if src else []
        law=(MaskLaw(s,self.c,vs,src) if self.cache is None else
             TransportLaw(s,self.c,vs,src,self.parent.pop(seq),self.cache))
        child=Menu(s,law,vs)
        if abs(child.loss-z)>1e-7:
            raise ArithmeticError("transport mismatch")
        self.work.pop(k)
        heapify(self.work)
        self.open+=neg
        del self.pending[seq],self.band[seq]
        self.level=depth+1
        self.apply(child,-neg)
        return depth+1,law.width

def select(rows,hi,flo,ehi,whi,mode,c):
    # Amount a single subtree could still remove from the blocking constraints.
    def key(i,k):
        r=rows[i]
        neg,seq,t,z,unit=r.work[k]
        lo,up=r.band[seq]
        width=prev.suffix(np.diff(np.r_[0.,r.h]),up-lo)
        score=0.
        if hi>=-EPS or flo<=EPS:
            score=z/r.high+up[0]-lo[0]
        if ehi.max()>ETA:
            score+=float(np.max(width[ehi>ETA]/(r.high-np.r_[0.,r.h[:-1]][ehi>ETA])))
        if mode!="open" and whi>ETA:
            score+=min(t.budgets.recovery_remaining*c.lambda_r,z)/r.high
        return (neg*(score+1e-9)/unit,neg,i,seq)
    return min(((i,k) for i,r in enumerate(rows) for k in range(len(r.work))),
               key=lambda x:key(*x))

def compare(engine,m,q,k,j):
    before=engine.used
    limit=engine.limit-base.reserve(m.s)
    mode=engine.mode
    cache=Kernels() if mode!="limited" and len(m.s.graph.logical_nodes)<=8 else None
    level=steps=0
    reach.cache_clear()
    rows=[]
    m.meta.update(switched=0,interrupted=1,decision="budget")
    def charge():
        if engine.used>=limit:
            raise ExactLimitExceeded("continuation reserve")
        engine.charge()
    try:
        with count_eliminations(charge):
            rows=[TimingBranch(m,i,q,cache) for i in (k,j)]
            while True:
                a,b=[x.snapshot() for x in rows]
                if engine.observe is not None:
                    engine.observe(a,b)
                lo,hi=a[0]-b[1],a[1]-b[0]
                flo,fhi=b[2]-a[3],b[3]-a[2]
                el,eh=gaps(a,b,8)
                wl,wh=a[10]-b[11],a[11]-b[10]
                m.meta.update(interval=[lo,hi,flo,fhi,wl,wh],premium_hi=eh.tolist(),
                              premium_lo=el.tolist(),prices=[a[10:12],b[10:12]])
                if gate(mode,engine.c,hi,flo,max(eh),wh):
                    m.meta.update(switched=1,interrupted=0,decision="certified")
                    return k
                reject=lo>=EPS or fhi< -EPS or max(el)>ETA
                if mode!="open":
                    reject|=wl>(ETA if mode=="guard" else 1+ETA)
                    if mode!="guard":
                        reject|=lo+engine.c.lambda_r*max(0.,wl)>=EPS
                if reject or not any(r.work for r in rows):
                    m.meta.update(interrupted=0,decision="reject")
                    return j
                if steps>=MAX_EXPANSIONS:
                    m.meta.update(decision="expansion_cap")
                    return j
                i,t=select(rows,hi,flo,eh,wh,mode,engine.c)
                dep,width=rows[i].expand(t)
                steps+=1
                level=max(level,dep)
                m.law.width=max(m.law.width,width)
    except ExactLimitExceeded:
        return j
    finally:
        m.meta.update(extra=engine.used-before,expanded=steps,level=level,
                      hits=cache.hits if cache else 0,kernels=len(cache.cache) if cache else 0,
                      reused=sum(r.reused for r in rows),narrow=sum(r.narrow for r in rows))

class Switch(base.Corrected):
    law_class=MaskLaw
    def __init__(self,c,limit,mode,observe=None):
        self.observe=observe
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__(c,limit,mode)

    def policy(self,m):
        _,plain,q=prior.vectors(m,"check")
        j=stable.winner(q)
        i=stable.winner(plain)
        chosen=j
        m.meta.update(proposal=list(stable.action(m,q,j)[1:]),
                      original=list(stable.action(m,plain,i)[1:]))
        if not self.fired:
            k=alternative(m,q,j)
            # Existing source conflicts have precedence, exactly as in v0.9.36.
            if 0<i<len(m.d) and 0<j<len(m.d) and i!=j:
                self.fired=True
                m.meta.update(conflict=1,local=float(q[j]-q[i]))
                mode=self.mode
                try:
                    self.mode="sharp"
                    chosen=prev.resolve(self,m,q,i,j)
                finally:
                    self.mode=mode
                m.meta.update(retain=int(chosen==i))
            elif k is not None:
                self.fired=True
                m.meta.update(timing=1,alt=list(stable.action(m,q,k)[1:]),
                              gap=float(q[j]-q[k]))
                if self.mode in ("freeze","local"):
                    chosen=k if self.mode=="local" else j
                    m.meta.update(switched=int(chosen==k),decision=self.mode)
                else:
                    chosen=compare(self,m,q,k,j)
                m.meta.update(direct_now=int(chosen==k and k<len(m.d)),
                              verify_now=int(chosen==k and k>=len(m.d)))
        return stable.action(m,q,chosen)

ARMS={**{k:prev.ARMS[k] for k in ("fast","check","sharp")},**dict.fromkeys(MODES,Switch)}

def make(u,c,limit):
    return Switch(c,limit,u) if u in MODES else prev.make(u,c,limit)

def audit(rec):
    arms=rec['arms']
    stable.common(arms)
    for name in MODES:
        a=arms[name]
        assert a["timing"]+a["conflict"]<=1
        assert a["switched"]==a["direct_now"]+a["verify_now"]<=a["timing"]
        assert a["timing"]==arms['freeze']['timing']
        baseline=arms["check"] if a["timing"] else arms["sharp"]
        if not a["switched"]:
            assert all(x['plan']==y['plan'] for x,y in zip(a["trace"],baseline["trace"]))
            assert a["j"]==baseline["j"] and a["decisions"]==baseline["decisions"]
        for x,y in zip(a["trace"],baseline["trace"]):
            if x["plan"]!=y["plan"]:
                assert x["switched"] and x["plan"]==x["v1"]==x["alt"]
                assert y["plan"]==x["proposal"] and y["plan"][1]==x["plan"][1]
                assert name=="local" or x["decision"]=="certified"
                break
