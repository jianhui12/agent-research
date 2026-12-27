"""Adaptive search with immediate last-addition review and committed version lineage."""
from dataclasses import dataclass,replace
from importlib import import_module
from time import monotonic

from .budget_manager import BudgetManager
from .graph import DependencyGraph
from .recovery_engine import RecoveryEngine
from .wide_bank import call, product, signals


@dataclass(frozen=True)
class Rule:
    early: bool=True
    protect: bool=True
    full: bool=False
    probe: object=None
    review: object=None
    accept: object=None
    repeat: object=None
    group_skip: object=None


def old_probe(i,x,y,b,c,leaf):
    return leaf or b!=1


def rule(name):
    if name=="legacy":
        return Rule(probe=old_probe)
    if name=="full":
        return Rule(early=False,protect=False,full=True)
    if name=="leaf":
        return Rule(early=False,protect=False,probe=lambda i,x,y,b,c,leaf:leaf)
    if name=="initial":
        return Rule(early=False,protect=False,probe=lambda *a:False)
    if name.startswith("all_"):
        return replace(rule(name[4:]),early=False,full=True,protect=False)
    if name.startswith("off_"):
        return replace(rule(name[4:]),review=None)
    return import_module(".wide"+str(int(name[1:])),__package__).RULE


def index(table):
    out={(a["role"],a["i"],a["x"]):a for a in table}
    assert len(out)==len(table)
    return out


class Meter:
    def __init__(self,t,lookup):
        self.t=t
        self.lookup=lookup
        self.paid={}
        self.q=self.a=0

    def read(self,role,i,x):
        k=role,i,x
        if k not in self.paid:
            self.q+=int(role in ("add","add2"))
            self.a+=int(role=="a")
            assert self.q<=self.t["budgets"][0] and self.a<=self.t["budgets"][1]
            item=self.lookup(*k)
            assert (item["role"],item["i"],item["x"])==k
            self.paid[k]=item
        return self.paid[k]


def materialize(t,old,ys,sources):
    g=DependencyGraph()
    def vid(i):
        return g.get_current_version("D"+str(i)).version_id
    for i,p in enumerate(t["parent"]):
        k="D"+str(i)
        g.add_node(k)
        g.add_version(k,old[i],metadata={"repair_mode":"replay"})
        g.record_execution("seed"+str(i),"initial",[] if p is None else [vid(p)],[vid(i)])
    engine=RecoveryEngine(g,BudgetManager(*t["budgets"]),success_uniform=lambda *args:0.,
                          recovery_semantics="transactional")
    def replay(node,inputs):
        j=int(node[1:])
        assert len(inputs)==1 and inputs[0].value==ys[t["parent"][j]]
        return ys[j]
    writes=0
    for i in sources:
        tx=engine.recover(vid(i),repair=lambda v:ys[i],recompute=replay)
        assert tx.transaction_status=="committed"
        writes+=len(tx.replacements)
    g.validate_graph()
    for i,p in enumerate(t["parent"]):
        assert g.versions[vid(i)].value==ys[i]
        assert list(g.graph.predecessors(vid(i)))==([] if p is None else [vid(p)])
    return writes


def run(t,old,name,lookup,live=False):
    cfg=rule(name)
    start=monotonic()
    meter=Meter(t,lookup)
    leaves=t["leaves"]
    parents=t["parent"]
    staged=list(old)
    active=[False]*len(old)
    roots=[]
    notes=[]
    if cfg.early:
        for j in leaves:
            meter.read("a",j,old[parents[j]])
    for i,(p,(const,b,c)) in enumerate(zip(parents,t["spec"])):
        x=const if p is None else staged[p]
        force=p is not None and active[p]
        leaf=i in leaves
        y0=old[i]
        if not (force or cfg.full or cfg.probe(i,x,y0,b,c,leaf)):
            continue
        if (leaf and not force and not cfg.full and cfg.group_skip and
                cfg.group_skip(t,old,i,x)):
            continue
        a=meter.read("a",i,x)
        y=a["value"]
        prod=product(a)
        flags=signals(prod,y,c)
        checked=False
        used=False
        if (cfg.review and any(flags) and meter.q<t["budgets"][0]
                and cfg.review(flags,b,c,leaf)):
            checked=True
            proposal=meter.read("add",i,prod)["value"]
            if proposal is not None and (not cfg.accept or cfg.accept(prod,proposal,c)):
                y=proposal
                used=True
            if (cfg.repeat and cfg.repeat(prod,proposal,c) and meter.q<t["budgets"][0]):
                retry=meter.read("add2",i,prod)["value"]
                if not cfg.repeat(prod,retry,c):
                    y=retry
                    used=True
        notes.append([i,checked,used])
        if not force and not cfg.full:
            if y is None or y==y0:
                continue
            if cfg.protect and not leaf and i and y==x:
                continue
            if cfg.protect and leaf and y0 is not None and signals(prod,y,c)[0]:
                continue
        # Rebound descendants must never take a result computed on stale inputs.
        if not force:
            roots.append(i)
        active[i]=True
        staged[i]=y
    before_graph=monotonic()
    writes=materialize(t,old,staged,roots)
    end=monotonic()
    req=list(meter.paid.values())
    service=sum(x["seconds"] for x in req)
    elapsed=end-start+(0 if live else service)
    return dict(final=staged,sources=roots,notes=notes,requests=list(meter.paid),
                w=meter.a,q=meter.q,calls=len(req),writes=writes,seconds=elapsed,
                invalid=sum(x["invalid"] for x in req),service=service,graph_s=end-before_graph,
                model_s=sum(x["model_s"] for x in req),live=live,
                tokens=sum(x["input"]+x["output"] for x in req))
