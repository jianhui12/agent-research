"""Certificates for the final observable decision. No offline values or labels."""
from heapq import heapify
import numpy as np
from . import pair_v0933 as prev
from .pair_v0933 import base,EPS,stable,prior
from .pair_v0930 import scopes
from .joint_actions import recovery_candidates,recovery_source_cost
from .exact_belief import count_eliminations,ExactLimitExceeded
from .pair_moments import joint,loss_grid


def forest(weights):
    """Two independent maxima over antichains of a laminar family."""
    roots={}
    for scope,(raw,net) in sorted(weights.items(),key=lambda x:len(x[0])):
        inside=[s for s in roots if s<scope]
        a=b=0.
        for s in inside:
            x,y=roots.pop(s)
            a+=x
            b+=y
        roots[scope]=(max(a,raw),max(b,net))
    return sum(x for x,_ in roots.values()),sum(y for _,y in roots.values())


def data(m):
    if not hasattr(m,"_terminal_scopes"):
        vs=m.law.sources[1:]
        cover=scopes(m.s,vs)
        fees={v:recovery_source_cost(m.s,v)+sum(
            m.s.graph.versions[a].recompute_cost for a in nodes if a!=v)
            for v,nodes in cover.items()}
        # Cache per Menu (observed history), never across verification labels.
        nonempty=np.any(m.law.delta!=0.,axis=0)
        m._terminal_scopes=(cover,fees,m.law.mass@m.law.delta,nonempty)
    return m._terminal_scopes


def lower(m,u,t,z,largest):
    """Return lower bounds on cost and failure, and whether STOP is forced."""
    # A verified version can be replaced. Empty feasible_candidates is insufficient.
    if t.budgets.verification_remaining>=min(t.graph.versions[n.current_version_id].verify_cost
                                               for n in t.graph.logical_nodes.values()):
        return 0.,0.,False
    cover,fees,delta,known=data(m)
    committed=t.current_version_id(m.s.graph.versions[u].node_id)!=u
    debit=delta[m.law.sources.index(u)] if committed else 0.
    weights={}
    stop=True
    for i,v in enumerate(m.law.sources[1:],1):
        if fees[v]>t.budgets.recovery_remaining+EPS:
            continue
        if committed and cover[v]<=cover[u]:
            gain=0.
        else:
            # A missing column is not evidence of a useless recovery. Even a
            # genuinely zero column can safely fall back to the old bound.
            if not known[i]:
                return 0.,0.,False
            gain=float(delta[i]-(debit if committed and cover[u]<cover[v] else 0.))
        net=gain-m.law.c.lambda_r*fees[v]
        stop=stop and net < -EPS
        weights[frozenset(cover[v])]=(gain,net)
    raw,net=forest(weights)
    # No profitable transaction implies STOP. Otherwise a future success
    # can change at most the aggregate semantic improvement of an antichain.
    semantic=z if stop else max(0.,z-raw-EPS)
    return max(0.,z-net-EPS),semantic/largest,stop


class Tail(prev.Conditional):
    def __init__(self,m,i,q):
        self.pending={}
        self.level=0
        self.certified=0
        self.low_water=self.f_water=0.
        super().__init__(m,i,q,True)

    def recover(self,s,v,weight):
        last=self.number
        super().recover(s,v,weight)
        for neg,seq,t,z,_ in self.work:
            if seq<=last:
                continue
            l,f,stop=lower(self.menu,v,t,z,self.high)
            self.pending[seq]=(self.level,l,f,stop)
            self.certified+=int(stop)

    def bounds(self):
        l,u,f,h=super().bounds()
        self.low_water=max(self.low_water,l+sum(-w*self.pending[k][1] for w,k,*_ in self.work))
        self.f_water=max(self.f_water,f+sum(-w*self.pending[k][2] for w,k,*_ in self.work))
        if self.low_water>u+EPS or self.f_water>h+EPS:
            raise ArithmeticError("bad semantic envelope")
        return [min(u,self.low_water),u,min(h,self.f_water),h]


def width_choice(rows):
    # Undiscounted Satia-Lave leaf priority, restricted to two fixed policies.
    return min(((i,j) for i,b in enumerate(rows) for j in range(len(b.work))),
               key=lambda ij:(rows[ij[0]].work[ij[1]][0]*rows[ij[0]].work[ij[1]][3],
                              rows[ij[0]].work[ij[1]][0],ij[0],rows[ij[0]].work[ij[1]][1]))


def terminal(t,c):
    targets={t.current_version_id(y.logical_node_id) for y in c.targets}
    axes,mass=joint(t,t.observations,targets)
    loss=loss_grid(t,c,axes)
    return float(np.sum(mass*loss)),float(np.sum(mass*(loss>0)))


def resolve(engine,m,q,k,j):
    mode=engine.mode
    old=engine.used
    limit=engine.limit-base.reserve(m.s)
    if mode in ("rate","width"):
        rows=[prev.Conditional(m,i,q,mode=="rate") for i in (k,j)]
    else:
        rows=[Tail(m,i,q) for i in (k,j)]
    chosen=j
    level=closed=opened=0
    m.meta.update(abstain=1)
    try:
        with count_eliminations(engine.charge):
            while True:
                a,b=[row.bounds() for row in rows]
                lo,hi=a[0]-b[1],a[1]-b[0]
                flo,fhi=b[2]-a[3],b[3]-a[2]
                m.meta.update(bounds=[lo,hi,flo,fhi])
                if engine.observe is not None:
                    engine.observe(a,b)
                if hi< -EPS and flo>EPS:
                    m.meta.update(abstain=0,saved=-hi,safer=flo)
                    chosen=k
                    break
                if lo>=EPS or fhi< -EPS or not any(x.work for x in rows):
                    m.meta.update(abstain=0)
                    break
                r,l=width_choice(rows) if mode=="width" else prev.select(rows,"rate",hi,-flo)
                row=rows[r]
                neg,seq,s,z,_=row.work[l]
                depth,stop=0,False
                if isinstance(row,Tail):
                    depth,_,_,stop=row.pending[seq]
                finish=mode=="early" and stop
                need=1 if finish else 1+len(recovery_candidates(s))
                if engine.used+need>limit:
                    break
                if finish:
                    loss,bad=terminal(s,engine.c)
                    if abs(loss-z)>1e-7:
                        raise ArithmeticError("terminal loss")
                    row.end-=neg*loss
                    row.bad-=neg*bad
                    closed+=1
                else:
                    child=base.open_menu(s,engine.c)
                    if abs(child.loss-z)>1e-7:
                        raise ArithmeticError("posterior mismatch")
                    m.law.width=max(m.law.width,child.law.width)
                row.work.pop(l)
                heapify(row.work)
                row.open+=neg
                if isinstance(row,Tail):
                    del row.pending[seq]
                if not finish:
                    opened+=1
                    if isinstance(row,Tail):
                        row.level=depth+1
                        level=max(level,depth+1)
                    row.apply(child,-neg)
    except ExactLimitExceeded:
        return j
    finally:
        m.meta.update(extra=engine.used-old,closed=closed,expanded=opened,
                      proved=sum(getattr(x,"certified",0) for x in rows),
                      level=level if isinstance(rows[0],Tail) else -1)
    return chosen


class Adaptive(base.Corrected):
    def __init__(self,c,limit,mode,observe=None):
        if mode not in ("width","floor","early","rate"):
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


ARMS={"fast":None,"check":prior.Review,"step":base.Corrected,"width":Adaptive,
      "rate":prev.Guided,"floor":Adaptive,"early":Adaptive}
EXTRA=prev.EXTRA+("closed","proved")


def make(u,c,limit):
    if u in ("width","floor","early"):
        return Adaptive(c,limit,u)
    return prev.make(u,c,limit)


def audit(rec):
    arms=rec["arms"]
    stable.common(arms)
    for u in ("step","width","rate","floor","early"):
        a=arms[u]
        assert 0<=a["retain"]<=a["conflict"]==arms["rate"]["conflict"]<=1
        assert 0<=a["extra"]<=a["spent"] and a["closed"]<=a["proved"]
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
