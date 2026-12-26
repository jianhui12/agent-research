"""Frozen terminal interventions. No access to the evaluation world."""
from math import prod
from time import process_time_ns
from types import SimpleNamespace
import networkx as nx
import numpy as np
from .pair_v0953 import SymLaw, Symmetric


def healthy(mass,n):
    # Array index is the set of old bits required to be correct.
    a=mass.copy()
    for i in range(n):
        x=a.reshape(-1,2,1<<i)
        x[:,1]+=x[:,0]
    return a[::-1]


def configurations(law,b,a):
    ids=sorted(set(b)|set(a))
    s=[frozenset(u for j,u in enumerate(ids) if mask>>j&1)
       for mask in range(1<<len(ids))]
    p=[prod(law.pc[u] for u in k if not any(law.cover[u]<law.cover[v] for v in k))
       for k in s]
    for i in range(len(ids)):
        for j in range(len(s)):
            if not j>>i&1:
                p[j]-=p[j|1<<i]
    if min(p)<-1e-10 or abs(sum(p)-1)>1e-9:
        raise ArithmeticError("operation law")
    return [(k,v) for k,v in zip(s,p) if v>0]


class TwinLaw(SymLaw):
    def __init__(self,*args):
        self.outcomes={}
        super().__init__(*args)

    def observe_success(self,i,t,new,axes,q,remove):
        super().observe_success(i,t,new,axes,q,remove)
        self.outcomes[i]=t.candidate.graph


def compile_event(law,b,a,commits):
    # Each common new vertex has the same downstream closure. Its two
    # old/new input lists may differ. Shared edges enter only once.
    old={u:1<<i for i,u in enumerate(reversed(law.axes))}
    required=set()
    graph=nx.DiGraph()
    survival={}
    for plan in (b,a):
        covered={}
        for i in plan:
            if i not in commits:
                continue
            g=law.outcomes[i]
            for u in sorted(law.cover[i]):
                name=g.versions[u].node_id
                v=g.logical_nodes[name].current_version_id
                covered[u]=v
                assert v not in old
                x=g.versions[v]
                t=1.-x.intrinsic_error_prob
                assert survival.setdefault(v,t)==t
                graph.add_node(v)
                for parent in g.graph.predecessors(v):
                    prob=g.graph.edges[parent,v]["propagation_prob"]
                    if graph.has_edge(parent,v):
                        assert graph.edges[parent,v]["p"]==prob
                    graph.add_edge(parent,v,p=prob)
        required.update(covered.get(u,u) for u in law.targets.values())
    bits=old.copy()
    rules={}
    for v in nx.lexicographical_topological_sort(graph):
        if v in old:
            continue
        bit=bits[v]=1<<len(bits)
        rows=[(0,survival[v])]
        for u in sorted(graph.predecessors(v)):
            r=graph.edges[u,v]["p"]
            rows=[(mask|k,w*h) for mask,w in rows for k,h in ((0,1-r),(bits[u],r)) if w*h]
        rules[bit]=rows
    return sum(bits[v] for v in required),rules


class Frontier:
    def __init__(self,law,b,a):
        self.guard=(1<<len(law.axes))-1
        self.good=healthy(law.mass,len(law.axes))
        self.jobs={}
        self.rules=[]
        self.done=0.
        self.nodes=0
        for k,p in configurations(law,b,a):
            mask,rules=compile_event(law,b,a,k)
            idx=len(self.rules)
            self.rules.append(rules)
            self.add(idx,mask,p)

    def add(self,i,mask,w):
        if mask<=self.guard:
            self.done+=w*self.good[mask]
        else:
            self.jobs[i,mask]=self.jobs.get((i,mask),0.)+w

    def weight(self,key):
        return self.jobs[key]*self.good[key[1]&self.guard]

    def step(self,key):
        i,mask=key
        amount=self.jobs.pop(key)
        bit=1<<(mask.bit_length()-1)
        for parents,p in self.rules[i][bit]:
            self.add(i,(mask^bit)|parents,p*amount)
        self.nodes+=1

    def limits(self,p,q):
        rem=sum(self.weight(key) for key in self.jobs)
        lo=max(0.,p-q,p-self.done-rem)
        hi=min(p,1-q,p-self.done)
        if lo>hi+1e-8:
            raise ArithmeticError("inconsistent terminal bounds")
        return lo,max(lo,hi)


def pair(m,first):
    law=m.law
    g=m.d-law.bonus*(law.mass@law.ok[:,:len(m.d)]-law.mass@law.ok[:,0])
    raw=law.mask@g
    score=raw+law.bonus*(law.mass@law.ok-law.mass@law.ok[:,0])
    b=int(np.argmax(score.round(11)))
    if not b:
        return None
    def ordered(i):
        group=law.groups[i]
        j=max(group,key=lambda k:round(float(m.d[k]),11))
        return (j,)+tuple(k for k in group if k!=j)
    left=ordered(b)
    assert law.sources[left[0]]==first
    ids=[j for j in range(1,len(raw)) if raw[j]>1e-9 and ordered(j)[0]!=left[0]
         and all(law.pc[i]>0 for i in law.groups[j])]
    if not ids or not all(law.pc[i]>0 for i in left):
        return None
    a=max(ids,key=lambda j:round(float(raw[j]),11))
    p,q=law.mass@law.ok[:,[b,a]]
    wide=law.mask@np.asarray(law.wide)
    return SimpleNamespace(b=left,a=ordered(a),p=float(p),q=float(q),
             cost=float(raw[b]-raw[a]),width=float(wide[a]-wide[b]))


def solve(law,t):
    f=Frontier(law,t.b,t.a)
    while f.jobs:
        f.step(next(iter(f.jobs)))
    lo,hi=f.limits(t.p,t.q)
    assert abs(lo-hi)<1e-8
    return dict(lo=lo,hi=hi,nodes=f.nodes,complete=1)


class Endgame(Symmetric):
    law_class=TwinLaw
    mode="gate"
    solver=staticmethod(solve)

    def eligible(self,t,law):
        return t.cost<=law.c.lambda_r+1e-10 and t.width<=1e-10

    def policy(self,m):
        action=super().policy(m)
        self.pick=None
        if action[1]=="recover" and m.s.budgets.verification_remaining<=1:
            t=pair(m,action[2])
            if t is not None:
                law=m.law
                names=lambda g:[law.sources[i] for i in g]
                m.meta.update(offers=1,base_plan=names(t.b),alt_plan=names(t.a),
                              prob0=t.p,prob1=t.q,delta_j=t.cost,delta_w=t.width)
                choose=self.mode=="force"
                if self.mode=="gate":
                    begin=process_time_ns()
                    report=self.solver(law,t)
                    elapsed=(process_time_ns()-begin)*1e-9
                    choose=self.eligible(t,law) and report["hi"]<=.05+1e-10
                    m.meta.update(cputime=elapsed,**report)
                self.pick=names(t.a if choose else t.b)
                m.meta["admit"]=int(choose)
        return action

    def decide(self,s):
        if hasattr(self,"remaining_plan"):
            v=self.remaining_plan.pop(0) if self.remaining_plan else None
            kind="recover" if v else "stop"
            self.log.append(dict(plan=[kind,v],gain=0.,one=0.,spent=0,width=0,
                                 fixed=1))
            return SimpleNamespace(version_id=v,action_kind=kind,reason="reserved terminal plan")
        a=super().decide(s)
        if self.pick:
            self.remaining_plan=self.pick[1:]
            a.version_id=self.pick[0]
            self.log[-1]["plan"]=["recover",a.version_id]
        return a


class Anchor(Endgame):
    mode="anchor"


class Force(Endgame):
    mode="force"


def audit(r):
    for u,a in r["arms"].items():
        positions=[i for i,t in enumerate(a["trace"]) if t["plan"][0]=="recover"]
        a["recoveries"]=len(positions)
        a["between"]=sum(j>i+1 for i,j in zip(positions,positions[1:]))
        if u=="fast":
            continue
        assert a["offers"] in (0,1)
        for j,t in enumerate(a["trace"]):
            if t.get("offers"):
                path=[v["plan"][1] for v in a["trace"][j:-1]]
                assert path==t["alt_plan" if t["admit"] else "base_plan"]
                if "hi" in t and t["admit"]:
                    assert t["hi"]<=.05+1e-10


EXTRA=("offers","admit","nodes","complete","cputime")
