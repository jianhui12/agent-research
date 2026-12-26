"""Bound the sum of local opportunity losses, not realized path differences."""
import numpy as np
from . import pair_v0930 as r2

BUDGET=.01
TIE=1e-8


def winner(q):
    return int(np.argmax(q.round(11)))


def action(m,q,i):
    n=len(m.d)
    if i<n:
        return float(q[i]),"recover" if i else "stop",m.law.sources[i]
    return float(q[i]),"verify",m.vs[i-n]


class Allowance:
    def __init__(self,amount):
        self.left=amount

    def choose(self,old,q):
        i=winner(old)
        j=winner(q)
        gap=float(q.max()-q[i])
        use=self.left is not None and i!=j and gap<=self.left
        if use:
            self.left-=gap
        return (i if use else j),j,gap,use


def select(m,old,q,allowance):
    if np.any(old>q+1e-8):
        raise ArithmeticError("lost R1 option")
    i=winner(old)
    chosen,j,gap,use=allowance.choose(old,q)
    m.meta.update(r1=list(action(m,old,i)[1:]),base=float(old[i]),
        proposed=list(action(m,q,j)[1:]),opt=float(q[j]),gap=gap,
        retained=int(use),debit=gap if use else 0.,near=int(use and gap>TIE))
    return action(m,q,chosen)


class Stable(r2.Continued):
    def __init__(self,c,limit,budget):
        self.allowance=Allowance(budget)
        super().__init__(c,limit,self.policy)

    def policy(self,m):
        return select(m,*r2.actions(m,"both"),self.allowance)


def variability(tr):
    # Post-action state through terminal observation. No artificial STOP switch.
    if not tr:
        return 0.,0,0
    loss=np.array([t["loss"] for t in tr])
    backtrack=np.abs(np.diff(loss)).sum()-abs(loss[-1]-loss[0])
    actions=[t["plan"][0] for t in tr[:-1]]
    return max(0.,float(backtrack)),sum(x!=y for x,y in zip(actions,actions[1:])),len(actions)


def audit_pair(arms,u,ref,cap):
    a,b=arms[u],arms[ref]
    x,y=a["trace"],b["trace"]
    assert sum(t["debit"] for t in x)<=cap+1e-12
    k=None
    for i,(t,v) in enumerate(zip(x,y)):
        assert t["proposed"]==v["plan"] and abs(t["opt"]-v["gain"])<1e-8
        assert abs(t["loss"]-v["loss"])<1e-8 and t["spent"]==v["spent"]
        if t["plan"]!=v["plan"]:
            assert t["retained"] and t["r1"]==t["plan"]
            k=i
            break
    assert k is not None or len(x)==len(y)
    post=variability(x[k+1:]) if k is not None else (0.,0,0)
    base=variability(y[k+1:]) if k is not None else (0.,0,0)
    a.update(intervene=int(k is not None),first_index=-1 if k is None else k)
    for key,new,old in zip(("postB","postSwitch","postN"),post,base):
        a[key]=new
        a[key+"Ref"]=old


def common(arms):
    for u,a in arms.items():
        t=a["trace"]
        plans=[v["plan"][0] for v in t]
        indices=[i for i,x in enumerate(plans) if x=="recover"]
        a["between"]=sum(j>i+1 for i,j in zip(indices,indices[1:]))
        a["recoveries"]=len(indices)
        if u!="fast":
            a["B"],a["switch"],steps=variability(t)
            assert steps==a["decisions"]-1


def make(u,c,limit):
    if u in ("tie","stable"):
        return Stable(c,limit,TIE if u=="tie" else BUDGET)
    return r2.make(u,c,limit)


def audit(rec):
    a=rec["arms"]
    common(a)
    audit_pair(a,"tie","both",TIE)
    audit_pair(a,"stable","both",BUDGET)


EXTRA=("states","retained","debit","near")
ARMS={u:r2.ARMS[u] for u in ("fast","all","both")}
ARMS.update(tie=Stable,stable=Stable)
