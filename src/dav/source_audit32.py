"""Offline exact evaluation with a common continuation policy."""
import numpy as np
from .exact_belief import ExactBelief
from .joint_actions import recovery_candidates, recover_successors, verify_successors
from .pair_moments import Menu, joint, loss_grid
from .pair_v0931 import ReviewLaw, vectors
from .policy import feasible_candidates
from .stability31 import action, winner


def snapshot(s,c):
    sources=recovery_candidates(s)
    vs=feasible_candidates(s) if sources else []
    m=Menu(s,ReviewLaw(s,c,vs,sources),vs)
    _,old,q=vectors(m,"check")
    return m,old,q


def terminal(s,c):
    targets=[s.current_version_id(t.logical_node_id) for t in c.targets]
    assert all(s.is_usable(v) for v in targets)
    axes,mass=joint(s,s.observations,set(targets))
    count=np.indices(mass.shape).sum(axis=0)
    return np.array([(mass*loss_grid(s,c,axes)).sum(),
                     mass[count>=1].sum(),mass[count>=2].sum()])


def average(rows):
    total=0.
    out=np.zeros(3)
    for p,v,cost in rows:
        total+=p
        out+=p*v
        out[0]+=p*cost
    if abs(1-total)>1e-9:
        raise ArithmeticError("incomplete branches")
    return out


def edges(s,c,kind,v):
    if kind=="verify":
        fee=c.lambda_v*s.graph.versions[v].verify_cost
        belief=ExactBelief(s.graph,s.observations,max_factor_variables=18)
        for p,t,_ in verify_successors(s,v,belief):
            yield p,t,fee,False
    else:
        assert kind=="recover"
        for p,t,e,_ in recover_successors(s,v):
            yield p,t,c.lambda_r*e.recovery_spent,e.transaction_status=="committed"


def direct(s,c):
    # Explicitly enumerate every feasible final recovery, with STOP first.
    options=[terminal(s,c)]
    for u in recovery_candidates(s):
        options.append(average((p,terminal(t,c),fee)
                        for p,t,fee,_ in edges(s,c,"recover",u)))
    return min(options,key=lambda x:round(float(x[0]),11))


def restricted(s,c,commit,node):
    options=[direct(s,c)]
    for v in feasible_candidates(s):
        if commit and v!=s.current_version_id(node):
            continue
        options.append(average((p,direct(t,c),fee)
                       for p,t,fee,_ in edges(s,c,"verify",v)))
    return min(options,key=lambda x:round(float(x[0]),11))


def follow(s,c,counts,depth,plan=None):
    counts[0]+=1
    counts[1]=max(counts[1],depth)
    m,_,q=plan if plan is not None else snapshot(s,c)
    _,kind,v=action(m,q,winner(q))
    if kind=="stop":
        return terminal(s,c)
    def children():
        for p,t,fee,_ in edges(s,c,kind,v):
            if fee<=0:
                raise ValueError("audit requires positive prices")
            yield p,follow(t,c,counts,depth+1),fee
    return average(children())


def forced(s,c,u):
    counts=[0,0]
    local=[]
    full=[]
    backup=0.
    node=s.graph.versions[u].node_id
    for p,t,fee,ok in edges(s,c,"recover",u):
        plan=snapshot(t,c)
        m,_,q=plan
        local.append((p,restricted(t,c,ok,node),fee))
        backup+=p*(fee+m.loss-q.max())
        full.append((p,follow(t,c,counts,1,plan),fee))
    a,b=average(local),average(full)
    assert a[0]+1e-7>=backup>=b[0]-1e-7
    return dict(local=a.tolist(),full=b.tolist(),backup=float(backup),
                states=counts[0],depth=counts[1])


def compare(s,c,k,j):
    m,old,q=snapshot(s,c)
    a,b=forced(s,c,k),forced(s,c,j)
    for v,d in ((k,a),(j,b)):
        assert abs(d["local"][0]-(m.loss-q[m.law.sources.index(v)]))<1e-7
    out=dict(old=a,new=b,k=k,j=j,
        switch=action(m,old,winner(old))[1:]==("recover",k)
           and action(m,q,winner(q))[1:]==("recover",j))
    for mode in ("local","full"):
        x,y=a[mode],b[mode]
        out[mode]=[x[0]-y[0],y[1]-x[1],y[2]-x[2]]
    out["backup"]=a["backup"]-b["backup"]
    return out
