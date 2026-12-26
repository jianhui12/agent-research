"""One source conflict, a shared check continuation, and resumable two-source bounds."""
from copy import copy
from heapq import heappop,heappush
from math import floor
import numpy as np
from . import pair_v0931 as prior
from . import stability31 as stable
from .exact_belief import count_eliminations,ExactLimitExceeded
from .joint_actions import recover_successors,recovery_candidates
from .pair_moments import Menu,Rolling
from .policy import feasible_candidates

EPS=1e-8


class Branch:
    """Cash already paid, resolved losses, and posterior probability still open."""
    def __init__(self,s,c,v,local):
        self.c=c
        costs=[t.error_loss for t in c.targets]
        self.high,self.low=sum(costs),min(costs)
        if self.low<=0 or min(c.lambda_r,c.lambda_v)<=0:
            raise ValueError("positive loss and prices required")
        self.local=local
        self.cash=self.end=self.bad=self.open=0.
        self.work=[]
        self.number=0
        self.recover(s,v,1.)

    def recover(self,s,v,weight):
        total=0.
        for p,t,e,_ in recover_successors(s,v):
            total+=p
            if p<=0:
                continue
            self.cash+=weight*p*self.c.lambda_r*e.recovery_spent
            self.number+=1
            self.open+=weight*p
            heappush(self.work,(-weight*p,self.number,t))
        if abs(total-1.)>1e-10:
            raise ArithmeticError("lost operation mass")

    def apply(self,m,w):
        # Split visible labels for free in VE units, never in task cost.
        _,_,q=prior.vectors(m,"check")
        _,kind,v=stable.action(m,q,stable.winner(q))
        if kind=="stop":
            self.end+=w*m.loss
            self.bad+=w*float(m.law.mass[m.law.old>0].sum())
        elif kind=="recover":
            self.recover(m.s,v,w)
        else:
            prob=float(m.prob[m.vs.index(v)])
            self.cash+=w*self.c.lambda_v*m.s.graph.versions[v].verify_cost
            for p,y in ((prob,"fail"),(1-prob,"pass")):
                if p<=0:
                    continue
                t=m.s.fork()
                t.record_verification(v,y)
                law=copy(m.law)
                law.observe(v,y)
                self.apply(Menu(t,law,feasible_candidates(t)),w*p)

    def bounds(self):
        # STOP is feasible at every open state. The original plan is also feasible.
        lo=self.cash+self.end
        left=max(0.,self.open)
        hi=min(self.local+EPS,lo+left*self.high+EPS) if self.work else lo
        if hi+EPS<lo:
            raise ArithmeticError("continuation exceeds plan")
        extra=min(left,max(0.,hi-lo)/self.low) if self.work else 0.
        return [lo,max(lo,hi),self.bad,min(1.,self.bad+extra)]


def reserve(s):
    # Each real transaction consumes at least the cheapest attempted source.
    prices=[x for node in s.graph.logical_nodes.values()
            for a in [s.graph.versions[node.current_version_id]]
            for x in (a.repair_cost,a.recompute_cost)]
    if min(prices)<=0:
        raise ValueError("positive operation costs required")
    return (1+len(prices)//2)*floor(s.budgets.recovery_remaining/min(prices)+1e-10)


def open_menu(s,c):
    src=recovery_candidates(s)
    vs=feasible_candidates(s) if src else []
    return Menu(s,prior.ReviewLaw(s,c,vs,src),vs)


def resolve(engine,m,q,k,j,mode):
    """Outputs refer to old R2 source k and new check source j, in that order."""
    if mode=="keep":
        return k
    limit=engine.limit-reserve(m.s)
    before=engine.used
    rows=[Branch(m.s,engine.c,m.law.sources[i],float(m.loss-q[i])) for i in (k,j)]
    chosen=j
    m.meta.update(abstain=1)
    try:
        with count_eliminations(engine.charge):
            if mode=="step":
                costs=[]
                for row in rows:
                    total=row.cash
                    for neg,_,s in row.work:
                        if engine.used+1+len(recovery_candidates(s))>limit:
                            return j
                        child=open_menu(s,engine.c)
                        raw=prior.vectors(child,"check")[2]
                        total-=neg*(child.loss-float(raw.max()))
                        m.law.width=max(m.law.width,child.law.width)
                    costs.append(total)
                m.meta.update(backup=costs[0]-costs[1],abstain=0)
                return k if costs[0]<=costs[1]+EPS else j
            if mode!="cert":
                raise ValueError(mode)
            while True:
                a,b=[row.bounds() for row in rows]
                # G=J_old-J_new. Risk interval is P_new-P_old.
                lo,hi=a[0]-b[1],a[1]-b[0]
                flo,fhi=b[2]-a[3],b[3]-a[2]
                m.meta.update(bounds=[lo,hi,flo,fhi],open_mass=[x.open for x in rows])
                if hi< -EPS and flo>EPS:
                    m.meta.update(abstain=0,saved=-hi,safer=flo)
                    chosen=k
                    break
                if lo>=EPS or fhi< -EPS or not any(x.work for x in rows):
                    m.meta.update(abstain=0)
                    break
                row=min((x for x in rows if x.work),key=lambda x:x.work[0][0])
                neg,_,s=row.work[0]
                if engine.used+1+len(recovery_candidates(s))>limit:
                    break
                child=open_menu(s,engine.c)
                m.law.width=max(m.law.width,child.law.width)
                heappop(row.work)
                row.open+=neg
                row.apply(child,-neg)
    except ExactLimitExceeded:
        # No partial comparison is allowed to authorize a reversal.
        return j
    finally:
        m.meta.update(extra=engine.used-before)
    return chosen


class Corrected(Rolling):
    law_class=prior.ReviewLaw

    def __init__(self,c,limit,mode):
        self.fired=False
        self.mode=mode
        super().__init__(c,limit,self.policy)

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
            chosen=resolve(self,m,q,k,j,self.mode)
            m.meta.update(retain=int(chosen==k))
        return stable.action(m,q,chosen)


ARMS={"fast":None,"both":stable.r2.decide,
      "check":prior.Review,"keep":Corrected,"step":Corrected,"cert":Corrected}
EXTRA=("states","extra","conflict","retain","abstain","saved","safer")


def make(u,c,limit):
    if u in ("both","check"):
        return prior.make(u,c,limit)
    return Corrected(c,limit,u)


def audit(rec):
    arms=rec["arms"]
    stable.common(arms)
    for name in ("keep","step","cert"):
        a=arms[name]
        assert 0<=a["retain"]<=a["conflict"]<=1
        assert a["extra"]<=a["spent"]
        if name=="cert" and a["retain"]:
            assert min(a["safer"],a["saved"])>EPS and not a["abstain"]
        for t,b in zip(a["trace"],arms["check"]["trace"]):
            assert t["proposal"]==b["plan"] and abs(t["loss"]-b["loss"])<1e-7
            if t["plan"]!=b["plan"]:
                assert t["retain"] and t["plan"]==t["original"]
                break
        if not a["retain"]:
            assert [t["plan"] for t in a["trace"]]==[t["plan"] for t in arms["check"]["trace"]]
            assert a["j"]==arms["check"]["j"]
    assert arms["keep"]["conflict"]==arms["step"]["conflict"]==arms["cert"]["conflict"]
