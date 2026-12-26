"""Exact binary verification moments on a transactional, risk-neutral DAG."""
from types import SimpleNamespace
from math import inf
import numpy as np
from .exact_belief import ExactBelief,count_eliminations
from .joint_actions import recovery_candidates
from .objective import _partition
from .policy import feasible_candidates
from .recovery_risk import _operation_template


def loss_grid(s,c,axes):
    good,bad=_partition(s,c)
    loss=sum(t.blocked_loss for t in bad)
    for t,v in good:
        shape=[1]*len(axes)
        shape[axes.index(v)]=2
        loss=loss+t.error_loss*np.arange(2.).reshape(shape)
    return loss


def joint(s,obs,keep):
    return ExactBelief(s.graph,obs,max_factor_variables=18).joint_probabilities(keep)


class Law:
    """Rows are configurations of observable graph variables, never true labels."""
    def __init__(self,s,c,vs,sources,*,template=_operation_template,keep_success=False):
        self.c=c
        active={v for _,v in _partition(s,c)[0]}|set(vs)
        observe_success=getattr(self,"observe_success",None)
        if observe_success is not None:
            # Shared inputs must be conditioned on before multiplying two
            # fresh transaction moments. Never read their realized labels.
            active.update(node.current_version_id for node in s.graph.logical_nodes.values())
        infer=getattr(self,"_joint_provider",joint)
        self.axes,mass=infer(s,s.observations,active)
        self.width=len(self.axes)
        self.mass=mass.reshape(-1)
        self.old=np.broadcast_to(loss_grid(s,c,self.axes),mass.shape).reshape(-1)
        self.sources=[None]+sources
        self.g=np.zeros((mass.size,len(self.sources)))
        if keep_success:
            self.delta=np.zeros_like(self.g)
        self.replays=0
        for i,u in enumerate(sources,1):
            t=template(s,u,4096)
            self.replays+=t.replays
            self.g[:,i]=-c.lambda_r*t.spent
            if t.candidate is None:
                continue
            after=t.candidate
            keep=active|{v for _,v in _partition(after,c)[0]}
            if observe_success is not None:
                new=after.current_version_id(s.graph.versions[u].node_id)
                keep.add(new)
            axes,q=infer(after,s.observations,keep)
            self.width=max(self.width,len(axes))
            remove=tuple(i for i,v in enumerate(axes) if v not in active)
            if tuple(v for v in axes if v in active)!=self.axes:
                raise ArithmeticError("axes")
            if not np.allclose(q.sum(axis=remove),mass,atol=1e-10,rtol=1e-9):
                raise ArithmeticError("counterfactual changed old marginal")
            future=(q*loss_grid(after,c,axes)).sum(axis=remove).reshape(-1)
            delta=self.old-np.divide(future,self.mass,
                out=np.zeros_like(future),where=self.mass>0)
            if observe_success is not None:
                observe_success(i,t,new,axes,q,remove)
            self.g[:,i]+=t.p_commit*delta
            if keep_success:
                self.delta[:,i]=delta
        self.test={}
        for v in vs:
            a=s.graph.versions[v]
            shape=[1]*len(self.axes)
            shape[self.axes.index(v)]=2
            pair=np.array([1-a.verifier_specificity,a.verifier_sensitivity])
            self.test[v]=np.broadcast_to(pair.reshape(shape),mass.shape).reshape(-1)

    def observe(self,v,y):
        if y not in ("fail","pass"):
            raise ArithmeticError("bad evidence")
        self.mass=self.mass*(self.test[v] if y=="fail" else 1-self.test[v])
        total=self.mass.sum()
        if total<=0:
            raise ArithmeticError("impossible observation")
        self.mass/=total


class Menu:
    def __init__(self,s,law,vs):
        self.s=s
        self.law=law
        self.vs=vs
        self.n=n=len(vs)
        self.cost=np.array([s.graph.versions[v].verify_cost for v in vs])
        self.fee=self.cost*law.c.lambda_v
        self.allowed=(self.cost[:,None]+self.cost[None,:]<=s.budgets.verification_remaining)&~np.eye(n,dtype=bool)
        self.f=np.column_stack([law.test[v] for v in vs]) if n else np.empty((law.mass.size,0))
        self.w=law.mass[:,None]*law.g
        self.d=self.w.sum(0)
        self.loss=float(law.mass@law.old)
        self.x=self.f.T@self.w
        self.prob=self.f.T@law.mass
        self.b=np.stack((self.prob,1-self.prob),axis=1)
        self.side=np.stack((self.x,self.d-self.x),axis=1)
        self.branch=self.side.max(axis=2)
        self.single=self.branch.sum(1)-self.fee
        self.v1=self.best(self.single)
        self.pairs=0
        self.total=int(self.allowed.sum()//2)
        self.meta={}

    def best(self,values):
        # Source order is STOP then ID. Tied direct recovery precedes a test.
        idx=int(np.argmax(np.round(np.r_[self.d,values],11)))
        if idx<len(self.d):
            return float(self.d[idx]),"recover" if idx else "stop",self.law.sources[idx]
        i=idx-len(self.d)
        return float(values[i]),"verify",self.vs[i]

    def moment(self,i,j):
        self.pairs+=len(i)
        if len(i)==0:
            return np.empty((0,len(self.d)))
        return (self.f[:,i]*self.f[:,j]).T@self.w

    def after(self,i,j,ff):
        # For i first. Pay the second test only on the branch that requests it.
        a=self.x[i]-ff
        b=self.x[j]-ff
        c=self.d-self.x[i]-self.x[j]+ff
        val=np.stack((ff.max(1)+a.max(1),b.max(1)+c.max(1)),axis=1)
        return val-self.b[i]*self.fee[j,None]

    def refine(self,i,j,ff,branches):
        np.maximum.at(branches,i,self.after(i,j,ff))
        np.maximum.at(branches,j,self.after(j,i,ff))

    def exact(self):
        i,j=np.where(np.triu(self.allowed,1))
        vals=self.branch.copy()
        self.refine(i,j,self.moment(i,j),vals)
        return self.best(vals.sum(1)-self.fee)


def single(m):
    return m.v1


def two(m):
    return m.exact()


class Rolling:
    """One policy per simulated episode. Rebuild after every recovery."""
    law_class=Law

    def __init__(self,c,limit,search):
        self.c,self.limit,self.search=c,limit,search
        self.used=0
        self.log=[]
        self.previous=None
        self.law=None

    def charge(self):
        self.used+=1
        if self.used>self.limit:
            raise ArithmeticError("VE limit exceeded")

    def decide(self,s):
        vs=feasible_candidates(s)
        sources=recovery_candidates(s)
        if not sources:
            vs=[]
        before=self.used
        if self.previous is not None:
            self.law.observe(self.previous,s.observations[self.previous])
        else:
            if self.limit-self.used<1+len(sources):
                raise ArithmeticError("insufficient opening budget")
            with count_eliminations(self.charge):
                self.law=self.law_class(s,self.c,vs,sources)
        m=Menu(s,self.law,vs)
        gain,kind,v=self.search(m)
        if gain+1e-8<m.v1[0]:
            raise ArithmeticError("lost single-test fallback")
        self.previous=v if kind=="verify" else None
        self.log.append(dict(plan=[kind,v],v1=list(m.v1[1:]),gain=gain,one=m.v1[0],
               loss=m.loss,spent=self.used-before,width=self.law.width,pairs=m.pairs,
               available=m.total,**m.meta))
        return SimpleNamespace(version_id=v,action_kind=kind,reason="paired moment search")
