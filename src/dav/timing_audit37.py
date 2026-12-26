"""Independent full tree with no online kernel cache. For development audits only."""
from dataclasses import replace
import numpy as np
from .source_audit32 import terminal,edges,snapshot,action,winner
from .joint_actions import recover_successors
from .scenarios import ScenarioConfig,make_scenario
from .pair_moments import loss_grid,joint
from .tail_exact35 import worst
from .excess_audit36 import check,premium
from .pair_v0937 import Switch,gate,Menu,MaskLaw,recovery_candidates,feasible_candidates

def rebuild(row):
    s,c=make_scenario("fanout",ScenarioConfig(**row['config']),graph_seed=0)
    if row["weights"]:
        c=replace(c,targets=tuple(replace(t,error_loss=w) for t,w in zip(c.targets,row["weights"])))
    states=[s]
    for kind,u,z in row["prefix"]:
        states=[t for a in states for p,t,_,_ in edges(a,c,kind,u)
                if p>0 and abs(terminal(t,c)[0]-z)<1e-7]
    assert len(states)==1
    s=states[0]
    m,_,q=snapshot(s,c)
    assert list(action(m,q,winner(q))[1:])==row["ref"]
    assert list(m.v1[1:])==row["alt"]
    return s,c

def exact(s,c,kind,u):
    support=np.array([0.])
    for target in c.targets:
        support=np.unique(np.r_[support,support+target.error_loss])
    hist=np.zeros_like(support)
    fees=np.zeros(3)
    steps=0
    def successors(s,k,u):
        if k=="verify":
            for p,t,v,_ in edges(s,c,k,u):
                yield p,t,(v,0.,0.)
        else:
            assert k=="recover"
            for p,t,e,_ in recover_successors(s,u):
                w=e.recovery_spent if e.transaction_status=="rolled_back" and len(e.affected)>=2 else 0.
                yield p,t,(0.,c.lambda_r*e.recovery_spent,w)
    def walk(t,mass,k,u):
        nonlocal steps
        if k=="stop":
            ids={t.current_version_id(x.logical_node_id) for x in c.targets}
            axes,q=joint(t,t.observations,ids)
            x=loss_grid(t,c,axes)
            np.add.at(hist,np.searchsorted(support,x.ravel()),mass*q.ravel())
            return
        for p,a,fee in successors(t,k,u):
            if not p:
                continue
            steps+=1
            fees[:]+=mass*p*np.asarray(fee)
            m,_,q=snapshot(a,c)
            _,b,v=action(m,q,winner(q))
            walk(a,mass*p,b,v)
    walk(s,1.,kind,u)
    return dict(j=float(fees[:2].sum()+hist@support),verification=float(fees[0]),
                recovery=float(fees[1]),wide=float(fees[2]),steps=steps,
                support=support.tolist(),prob=hist.tolist(),fail=float(hist[1:].sum()),
                risk=worst(support,hist),survival=hist[:0:-1].cumsum()[::-1].tolist())

def evaluate(row):
    s,c=rebuild(row)
    u=row["ref"][1]
    x,y=[exact(s,c,*row[k]) for k in ("alt","ref")]
    a,b=(x,y) if row['alt'][0]=='recover' else (y,x)
    shadow=s.fork()
    cost=s.graph.versions[u].verify_cost
    shadow.budgets.spend_verification(cost)
    bridge=exact(shadow,c,"recover",u)
    delay=bridge["j"]-a["j"]
    value=bridge["j"]-b["j"]+c.lambda_v*cost
    gap=x["j"]-y["j"]
    f=y["fail"]-x["fail"]
    w=x["wide"]-y["wide"]
    e=premium(x)-premium(y)
    out=dict(**row,alt_law=x,ref_law=y,bridge=bridge,delay=delay,information=value,fee=c.lambda_v*cost,
             gap=gap,fail_gain=f,wide_gap=w,excess=e.tolist(),runs={})
    for mode in ("limited","open","guard","priced"):
        seen=[]
        def observe(l,r):
            for z,law in ((l,x),(r,y)):
                check(z,law)
                assert z[10]-1e-8<=law["wide"]<=z[11]+1e-8
            seen.append(1)
        policy=Switch(c,32*len(s.graph.logical_nodes),mode,observe)
        policy.used=row["charged"]
        vs=feasible_candidates(s)
        menu=Menu(s,MaskLaw(s,c,vs,recovery_candidates(s)),vs)
        _,kind,version=policy.policy(menu)
        z=menu.meta
        assert z.get("timing") and policy.used<=policy.limit
        oracle=bool(gate(mode,c,gap,f,max(e),w))
        assert not z["switched"] or oracle
        assert [kind,version]==row["alt" if z["switched"] else "ref"]
        assert len(seen)==z["expanded"]+1
        out["runs"][mode]=dict(oracle=oracle,checks=len(seen),**{k:z[k] for k in
             ("switched","extra","expanded","interrupted","decision","interval","premium_hi","hits","kernels")})
    return out
