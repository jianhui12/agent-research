"""Stop-loss order at a first observable disagreement, relative to check."""
from heapq import heapify
import numpy as np
from . import pair_v0935 as last
from .pair_v0935 import (EPS,base,prior,stable,MaskLaw,reach,survival,base_select,
                         recovery_candidates,feasible_candidates,Menu,finish,
                         count_eliminations,ExactLimitExceeded)

ETA=1e-9
MODES=("point","raw","excess","sharp")

def suffix(d,s):
    return np.cumsum((d*s)[::-1])[::-1]

def envelopes(h,lower,upper,minimum,maximum):
    """Extremal suffix integrals, not pointwise survival bounds."""
    d=np.diff(np.r_[0.,h])
    low,high=d@lower,d@upper
    if minimum>high+EPS or maximum<low-EPS or minimum>maximum+EPS:
        raise ArithmeticError("infeasible mean")
    a,b=lower,upper
    if minimum>low:
        # Place mandatory area as early as possible.
        slack=(upper-lower)*d
        need=minimum-low-np.r_[0.,np.cumsum(slack)[:-1]]
        a=lower+np.clip(need,0,slack)/d
    if maximum<high:
        # Choose the feasible-side upper bracket for the common clipping level.
        left,right=0.,1.
        for _ in range(44):
            mid=(left+right)/2
            if d@np.minimum(upper,np.maximum(lower,mid))<maximum:
                left=mid
            else:
                right=mid
        b=np.minimum(upper,np.maximum(lower,right))
    return suffix(d,a),suffix(d,b)

class OrderBranch(last.Branch):
    def __init__(self,m,i,q,mode):
        self.mode=mode
        self.reused=self.narrow=0
        self.track=None
        super().__init__(m,i,q,True)

    def recover(self,s,u,weight):
        before=self.number
        super().recover(s,u,weight)
        if self.mode=="raw":
            return
        # A strict STOP proof permits using the already integrated successor law.
        keep=[]
        for item in self.work:
            neg,seq,t,z,_=item
            if seq<=before or not self.pending[seq][3]:
                keep.append(item)
                continue
            prob=self.menu.law.targets(self.menu,u,t)
            self.record(-neg,z,survival(self.h,self.vals,prob))
            self.reused+=1
            self.open+=neg
            del self.pending[seq],self.band[seq]
        if len(keep)<len(self.work):
            self.work=keep
            heapify(self.work)

    def snapshot(self):
        v=super().snapshot()
        d=np.diff(np.r_[0.,self.h])
        lo,hi=suffix(d,self.lo_s),suffix(d,self.hi_s)
        if self.mode=="sharp":
            unpaid=sum(-w*(self.c.lambda_r*t.budgets.recovery_remaining+
                          self.c.lambda_v*t.budgets.verification_remaining)
                       for w,_,t,_,_ in self.work)
            a,b=envelopes(self.h,self.lo_s,self.hi_s,v[0]-self.cash-unpaid-1e-11,
                          v[1]-self.cash+1e-11)
            self.narrow+=int(np.any(a>lo+EPS) or np.any(b<hi-EPS))
            lo,hi=np.maximum(lo,a),np.minimum(hi,b)
        if self.track is not None:
            lo=np.maximum(lo,self.track[0])
            hi=np.minimum(hi,self.track[1])
        if np.any(lo>hi+EPS):
            raise ArithmeticError("inconsistent excess")
        self.track=(lo,hi)
        return v+[lo.tolist(),hi.tolist()]

def gaps(a,b,index):
    return np.array(a[index])-b[index+1],np.array(a[index+1])-b[index]

def resolve(engine,m,q,k,j):
    mode=engine.mode
    before=engine.used
    limit=engine.limit-base.reserve(m.s)
    reach.cache_clear()
    rows=[OrderBranch(m,i,q,mode) for i in (k,j)]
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
                el,eh=gaps(a,b,8)
                pl,ph=gaps(a,b,6)
                if mode=="point":
                    low,high,tol=pl,ph,ETA/rows[0].h[-1]
                else:
                    low,high,tol=el,eh,ETA
                m.meta.update(bounds=[lo,hi,flo,fhi],tail_gap=[tl,th],
                              excess=[el.tolist(),eh.tolist()],support=rows[0].h.tolist(),
                              order_max=float(high.max()),point_max=float(ph.max()),
                              risk=[a[4:6],b[4:6]],survival=[a[6:],b[6:]])
                if engine.observe is not None:
                    engine.observe(a,b)
                dual=hi< -EPS and flo>EPS
                if dual and high.max()<=tol:
                    m.meta.update(abstain=0,saved=-hi,safer=flo,reason="certified")
                    chosen=k
                    break
                if low.max()>tol or lo>=EPS or fhi< -EPS or not any(r.work for r in rows):
                    m.meta.update(abstain=0,reason="order" if low.max()>tol else "other")
                    break
                # Identical priority in all four order variants.
                guided+=int(dual)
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
                      reused=sum(x.reused for x in rows),narrow=sum(x.narrow for x in rows),
                      v_open=sum(x.labels for x in rows),v_bound=sum(x.positive for x in rows))
    return chosen

class Ordered(base.Corrected):
    law_class=MaskLaw

    def __init__(self,c,limit,mode,observe=None):
        if mode not in MODES:
            raise ValueError(mode)
        self.observe=observe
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


ARMS={"fast":None,"check":prior.Review,"tail":last.Sensitive,
      "point":Ordered,"raw":Ordered,"excess":Ordered,"sharp":Ordered}
EXTRA=last.EXTRA+("reused","narrow")

def make(u,c,limit):
    return Ordered(c,limit,u) if u in MODES else last.make(u,c,limit)

def audit(rec):
    arms=rec["arms"]
    stable.common(arms)
    for u in ("tail",)+MODES:
        a=arms[u]
        assert 0<=a["retain"]<=a["conflict"]==arms["tail"]["conflict"]<=1
        assert 0<=a["extra"]<=a["spent"] and a["closed"]+a["reused"]<=a["proved"]
        if a["retain"]:
            assert min(a["safer"],a["saved"])>EPS and not a["abstain"]
        for t,b in zip(a["trace"],arms["check"]["trace"]):
            assert t["proposal"]==b["plan"] and abs(t["loss"]-b["loss"])<1e-7
            if t["plan"]!=b["plan"]:
                assert t["retain"] and t["plan"]==t["original"]
                if u in MODES:
                    assert t["order_max"]<=ETA and t["reason"]=="certified"
                break
        if not a["retain"]:
            assert [t["plan"] for t in a["trace"]]==[t["plan"] for t in arms["check"]["trace"]]
            assert a["j"]==arms["check"]["j"]
