"""Conditional STOP caps and conflict-directed, cost-aware branch selection."""
from heapq import heappush,heappop,heapify
from . import pair_v0932 as base
from .pair_v0932 import EPS,stable,prior,recovery_candidates,feasible_candidates
from .exact_belief import count_eliminations,ExactLimitExceeded
from .joint_actions import recover_successors


def price(s):
    """A deterministic work proxy. No clock or oracle participates in a decision."""
    n=len(s.graph.logical_nodes)
    return (1+len(recovery_candidates(s)))*(1+len(feasible_candidates(s))/n)


def priority(w,z,unit,gap,risk,work):
    """Midpoint estimate of the remaining evidence obtainable from this subtree."""
    cost=min(max(0.,gap+EPS),.5*w*z)/unit
    fail=min(max(0.,risk+EPS),.5*w*min(1.,z/unit))
    return (cost+fail)/work


class Conditional(base.Branch):
    def __init__(self,m,i,q,priced):
        self.priced=priced
        self.menu=m
        super().__init__(m.s,m.law.c,m.law.sources[i],float(m.loss-q[i]))
        self.menu=None
        self.upper=self.local+EPS
        self.fail_upper=1.

    def apply(self,m,w):
        # Parent apply calls self.apply on each observed label and self.recover
        # only at a leaf. The current posterior therefore precedes the action.
        self.menu=m
        try:
            super().apply(m,w)
        finally:
            self.menu=None

    def recover(self,s,v,weight):
        m=self.menu
        assert s is m.s
        i=m.law.sources.index(v)
        # Conditional target loss on a successful transaction, before labels.
        after=m.loss-float(m.law.mass@m.law.delta[:,i])
        total=0.
        for p,t,e,_ in recover_successors(s,v):
            total+=p
            if p<=0:
                continue
            w=p*weight
            if hasattr(self,'_account_outcome'):
                self._account_outcome(w,e)
            self.cash+=w*self.c.lambda_r*e.recovery_spent
            self.number+=1
            self.open+=w
            if e.transaction_status not in ("committed","rolled_back"):
                raise ValueError("transactional replay required")
            z=after if e.transaction_status=="committed" else m.loss
            if not -EPS<=z<=self.high+EPS:
                raise ArithmeticError("invalid STOP cap")
            heappush(self.work,(-w,self.number,t,max(0.,z),price(t) if self.priced else 1.))
        if abs(total-1.)>1e-10:
            raise ArithmeticError("operation mass")

    def bounds(self):
        lo=self.cash+self.end
        # Intersect with earlier bounds, even when a verification temporarily
        # raises the cost of the plan 'stop on every remaining branch'.
        cost=sum(-neg*z for neg,_,_,z,_ in self.work)
        risk=sum(-neg*min(1.,z/self.low) for neg,_,_,z,_ in self.work)
        if self.work:
            self.upper=min(self.upper,lo+cost+EPS)
            self.fail_upper=min(self.fail_upper,self.bad+risk+EPS,
                                self.bad+max(0.,self.upper-lo)/self.low+EPS)
        else:
            if lo>self.upper+EPS or self.bad>self.fail_upper+EPS:
                raise ArithmeticError("terminal bound violation")
            self.upper,self.fail_upper=lo,self.bad
        if self.upper+EPS<lo or self.fail_upper+EPS<self.bad:
            raise ArithmeticError("inconsistent interval")
        return [lo,max(self.upper,lo),self.bad,max(self.fail_upper,self.bad)]


def select(rows,mode,gap,risk):
    if mode in ("cap","replay"):
        i=min((i for i,row in enumerate(rows) if row.work),key=lambda i:rows[i].work[0][0])
        return i,0
    def rank(i,l):
        neg,seq,_,z,work=rows[i].work[l]
        score=priority(-neg,z,rows[i].low,gap,risk,work)
        return -score,neg,i,seq
    return min(((i,l) for i,row in enumerate(rows) for l in range(len(row.work))),
               key=lambda pair:rank(*pair))


def resolve(engine,m,q,k,j,mode):
    before=engine.used
    limit=engine.limit-base.reserve(m.s)
    if mode=="replay":  # offline differential only, identical to original heap
        rows=[base.Branch(m.s,engine.c,m.law.sources[i],float(m.loss-q[i])) for i in (k,j)]
    else:
        rows=[Conditional(m,i,q,mode=="rate") for i in (k,j)]
    chosen=j
    m.meta.update(abstain=1,expanded=0)
    try:
        with count_eliminations(engine.charge):
            while True:
                a,b=[row.bounds() for row in rows]
                lo,hi=a[0]-b[1],a[1]-b[0]
                flo,fhi=b[2]-a[3],b[3]-a[2]
                m.meta.update(bounds=[lo,hi,flo,fhi],open_mass=[x.open for x in rows])
                if engine.observe is not None:
                    engine.observe(a,b)
                if hi< -EPS and flo>EPS:
                    m.meta.update(abstain=0,saved=-hi,safer=flo)
                    chosen=k
                    break
                if lo>=EPS or fhi< -EPS or not any(x.work for x in rows):
                    m.meta.update(abstain=0)
                    break
                r,l=select(rows,mode,hi,-flo)
                row=rows[r]
                neg,_,s,*rest=row.work[l]
                if engine.used+1+len(recovery_candidates(s))>limit:
                    break
                child=base.open_menu(s,engine.c)
                if engine.observe is not None and rest:
                    if abs(child.loss-rest[0])>1e-7:
                        raise ArithmeticError("incorrect conditional loss")
                m.law.width=max(m.law.width,child.law.width)
                if mode in ("cap","replay"):
                    heappop(row.work)
                else:
                    row.work.pop(l)
                    heapify(row.work)
                row.open+=neg
                row.apply(child,-neg)
                m.meta["expanded"]+=1
    except ExactLimitExceeded:
        return j
    finally:
        m.meta.update(extra=engine.used-before)
    return chosen


class Guided(base.Corrected):
    def __init__(self,c,limit,mode,observe=None):
        if mode not in ("cap","gain","rate","replay"):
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
            chosen=resolve(self,m,q,k,j,self.mode)
            m.meta.update(retain=int(chosen==k))
        return stable.action(m,q,chosen)


ARMS={"fast":None,"check":prior.Review,"step":base.Corrected,"cert":base.Corrected,
      "cap":Guided,"gain":Guided,"rate":Guided}
EXTRA=base.EXTRA+("expanded",)


def make(u,c,limit):
    if u in ("cap","gain","rate"):
        return Guided(c,limit,u)
    return base.make(u,c,limit)


def audit(rec):
    arms=rec["arms"]
    stable.common(arms)
    for u in ("step","cert","cap","gain","rate"):
        a=arms[u]
        assert 0<=a["retain"]<=a["conflict"]==arms["cert"]["conflict"]<=1
        assert 0<=a["extra"]<=a["spent"]
        if u!="step" and a["retain"]:
            assert min(a["safer"],a["saved"])>EPS and not a["abstain"]
        for t,b in zip(a["trace"],arms["check"]["trace"]):
            assert t["proposal"]==b["plan"] and abs(t["loss"]-b["loss"])<1e-7
            if t["plan"]!=b["plan"]:
                assert t["retain"] and t["plan"]==t["original"]
                break
        if not a["retain"]:
            assert [t["plan"] for t in a["trace"]]==[t["plan"] for t in arms["check"]["trace"]]
            assert a["j"]==arms["check"]["j"]
