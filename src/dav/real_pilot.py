"""A real integer DAG. No evaluator or reference answer is given to a policy."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import random
from time import monotonic
from .budget_sim import Watch
from .incremental import Incremental
from .objective import evaluate_realized
from .recovery_engine import RecoveryEngine
from .scenarios import ScenarioConfig, make_scenario
from . import pair_v0968, pair_v0975, pair_v0977

ARMS=("none","global","local","fast","v68","v75","v77")
CFG=ScenarioConfig(recovery_mode="derived",recovery_semantics="transactional",
    verification_budget=5,recovery_budget=10,verify_cost_low=1,verify_cost_high=1,
    repair_success=1.,recompute_success=1.,random_nodes=7,random_fan_in=1,random_targets=3)


def task(seed,episode):
    level=(episode//2)%3
    topo=("fanout","random_dag")[episode%2]
    case=seed*1000+episode
    rng=random.Random(case)
    s,c=make_scenario(topo,CFG,graph_seed=case)
    def coefficients(i):
        if i==0:
            lo,hi,low,high=[(11,49,2,9),(17,99,11,29),(101,599,23,99)][level]
            return rng.randint(lo,hi),rng.randint(low,high),rng.randint(1,49)
        return None,rng.randint(1,2+level),rng.randint(1,(39,99,399)[level])
    specs={"D"+str(i):coefficients(i) for i in range(7)}
    return s,c,dict(case=case,episode=episode,topology=topo,level=level,specs=specs)


def parents(s,v):
    return tuple(s.graph.versions[u] for u in s.graph.graph.predecessors(v))


def expression(spec,values):
    a,b,c=spec
    x=a if a is not None else values[0]
    return f"({x if x is not None else 'unknown'} * {b}) + {c}"


def prompt(role,expr,answer=None):
    if role=="verify":
        return (f"Audit this exact integer equality: {expr} = {answer}. "
                "Calculate its left side independently. Return JSON with verdict "
                "PASS if equal, FAIL if unequal. /no_think")
    text=("Recalculate from scratch. Check the multiplication and carry before answering."
          if role=="retry" else "Calculate the exact integer result.")
    return f"{text} Expression: {expr}. Return JSON with integer result. /no_think"


class Calls:
    def __init__(self,backend,case):
        self.backend=backend
        self.case=case
        self.cache={}
        self.log=[]

    def ask(self,role,node,index,expr,answer=None):
        verify=role=="verify"
        text=prompt(role,expr,answer)
        # Same noise for a parent correction, different cache key for new inputs.
        seed=int(sha256(f"{self.case}|{role}|{node}|{index}".encode()).hexdigest()[:7],16)
        key=(text,role,node,index,seed)
        if key not in self.cache:
            rec=self.backend.infer(text,verify,seed)
            rec.update(node=node,index=index,role=role,prompt=text,seed=seed,id=len(self.cache))
            self.cache[key]=rec
        rec=self.cache[key]
        self.log.append(rec["id"])
        return rec["value"]

    def metrics(self,ids):
        rows=list(self.cache.values())
        return {k:sum(rows[i][k] for i in ids)
                for k in ("seconds","model_s","input","output","invalid")}


def current(s):
    return {k:v.current_version_id for k,v in s.graph.logical_nodes.items()}


def fill(s,meta,book):
    for node,v in sorted(current(s).items()):
        arg=[u.value for u in parents(s,v)]
        s.graph.versions[v].value=book.ask("initial",node,1,expression(meta["specs"][node],arg))


def check(s,v,meta,book):
    a=s.graph.versions[v]
    expr=expression(meta["specs"][a.node_id],[u.value for u in parents(s,v)])
    y=book.ask("verify",a.node_id,a.version_index,expr,a.value)
    return y


def recover(s,v,meta,book):
    def write(node,inputs):
        old=s.graph.get_current_version(node)
        expr=expression(meta["specs"][node],[a.value for a in inputs])
        return book.ask("retry",node,old.version_index+1,expr)
    engine=RecoveryEngine(s.graph,s.budgets,recovery_semantics="transactional",
                          success_uniform=lambda a,old:0.)
    out=engine.recover(v,repair=lambda old:write(old.node_id,()),recompute=write)
    if any(e.reason for e in out.events):
        raise RuntimeError("model callback failed during recovery")
    s.record_recovery(out)
    return out


def planner(u,c,case):
    if u=="fast":
        return Watch(Incremental(c,limit=224,seed=case),False)
    if u in ("v68","v75","v77"):
        return {"v68":pair_v0968,"v75":pair_v0975,"v77":pair_v0977}[u].make(u,c,224)
    return None


def execute(u,initial,c,meta,book,*,review=None):
    s=initial.fork()
    targets=[t.logical_node_id for t in c.targets]
    p=planner(u,c,meta["case"])
    index=len(book.log)
    events=[]
    veto=None
    cost=0.
    for _ in range(18):
        start=monotonic()
        if p:
            a=p.decide(s.fork())
            act,v=a.action_kind,a.version_id
        elif u=="global" and not events:
            act,v="recover",s.current_version_id("D0")
        elif u=="local":
            done={e["node"] for e in events if e["act"]=="verify"}
            if events and events[-1].get("label")=="fail":
                act,v="recover",events[-1]["v"]
            elif len(done)<len(targets):
                act="verify"
                v=s.current_version_id(next(t for t in targets if t not in done))
            else:
                break
        else:
            break
        cost+=monotonic()-start
        if act=="stop":
            break
        event=dict(act=act,v=v,node=s.graph.versions[v].node_id)
        if act=="verify":
            label=check(s,v,meta,book)
            s.record_verification(v,label or "fail")
            event.update(label=label or "fail",invalid=int(label is None))
        elif act=="recover":
            if review is not None:
                t=monotonic()
                gate=review(s,v,targets,events,meta)
                cost+=monotonic()-t
                if not gate["allow"]:
                    veto=gate
                    break
                event["gate"]=gate
            before=current(s)
            out=recover(s,v,meta,book)
            event.update(status=out.transaction_status,spent=out.recovery_spent,
                         before=before,after=current(s),scope=len(out.affected)+1)
        else:
            raise ValueError(act)
        events.append(event)
    else:
        raise RuntimeError("policy did not stop")
    used=(224-p.policy.remaining if u=="fast" else p.used if p else 0)
    ids=book.log[index:]
    fees=s.costs_since()
    assert 0<=used<=224 and 0<=fees.verification<=5 and 0<=fees.recovery<=10
    assert len(ids)==fees.verification+fees.recovery
    trace=dict(actions=events,ids=ids,planning_s=cost,ve=used,**book.metrics(ids))
    if review is not None:
        trace["veto"]=veto
    return s,trace


def expected(spec,inputs):
    a,b,c=spec
    x=a if a is not None else inputs[0]
    return None if x is None else x*b+c


def answers(initial,meta):
    correct={}
    for node,v in sorted(current(initial).items()):
        correct[node]=expected(meta["specs"][node],[correct[p.node_id] for p in parents(initial,v)])
    return correct


def grade(s,c,trace,correct):
    truth={v:(a.value!=correct[a.node_id]) for v,a in s.graph.versions.items()}
    o=evaluate_realized(s,c,truth)
    targets=[t.logical_node_id for t in c.targets]
    def count(d):
        return sum(truth[d[node]] for node in targets)
    assert o.error_loss==20*count(current(s)) and not o.blocked_loss
    kinds=Counter()
    for e in trace["actions"]:
        if e["act"]!="recover":
            e["wrong"]=truth[e["v"]]
            continue
        e["prior"],e["post"]=count(e["before"]),count(e["after"])
        kinds[e["status"]]+=1
        kinds["helped" if e["post"]<e["prior"] else "hurt" if e["post"]>e["prior"] else "same"]+=1
        for name,old in e["before"].items():
            new=e["after"][name]
            if new==old:
                continue
            kinds["rewrites"]+=1
            kinds["fixed"]+=int(truth[old] and not truth[new])
            kinds["broken"]+=int(not truth[old] and truth[new])
            kinds["wrong_before"]+=int(truth[old])
            kinds["repeat_wrong"]+=int(truth[old] and s.graph.versions[old].value==s.graph.versions[new].value)
    trace.update(j=o.total,failed=int(o.error_loss>0),errors=count(current(s)),
                 verify=o.verification_cost,recover=o.recovery_cost,
                 final={k:s.graph.versions[v].value for k,v in current(s).items()},recovery=dict(kinds))
    return trace


def diagnostics(s,meta,book,correct):
    # Never feed an audited answer or corrected input back into any policy.
    rows=[]
    for name,v in sorted(current(s).items()):
        actual=s.graph.versions[v].value
        ins=parents(s,v)
        local=expected(meta["specs"][name],[u.value for u in ins])
        exposed=any(u.value!=correct[u.node_id] for u in ins)
        y=check(s,v,meta,book)
        rec=dict(node=name,version=v,output=actual,oracle=correct[name],local=local,
                 wrong=actual!=correct[name],local_wrong=actual is None or actual!=local,
                 exposed=exposed,valid_input=local is not None,verify=y)
        if exposed:
            expr=expression(meta["specs"][name],[correct[u.node_id] for u in ins])
            rec["intervened"]=book.ask("initial",name,1,expr)
        rows.append(rec)
    return rows


def episode(seed,ep,backend):
    t=monotonic()
    s,c,meta=task(seed,ep)
    book=Calls(backend,meta["case"])
    fill(s,meta,book)
    init=book.metrics(book.log)
    order=ARMS[ep%len(ARMS):]+ARMS[:ep%len(ARMS)]
    paths={u:execute(u,s,c,meta,book) for u in order}
    online_n=len(book.cache)
    online_s=monotonic()-t
    correct=answers(s,meta)
    arms={u:grade(paths[u][0],c,paths[u][1],correct) for u in ARMS}
    rows=diagnostics(s,meta,book,correct)
    return dict(**meta,order=order,config=asdict(CFG),initial=init,arms=arms,diagnostics=rows,
                calls=list(book.cache.values()),online_calls=online_n,online_s=online_s,
                seconds=monotonic()-t)
