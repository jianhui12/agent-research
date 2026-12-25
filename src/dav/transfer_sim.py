"""Paired simulations. All exact oracle and potential checks are post-timing."""
from time import perf_counter
from .budget_sim import Watch, evaluate
from .experiment_policies import make_benchmark_policy
from .incremental import Incremental
from .scenarios import make_scenario
from .simulator import SyntheticSimulator
from .source_sim import check_prefixes
from .terminal_sim import annotate
from .transfer import Transfer
from .recovery_risk import _conditional_risk

RATES = dict(Z=0,fast=32,flow=12,wide=64,held=32,dual=32,spend=32,
             resume=32,low=12,high=64,both=32,blow=12)
ARMS = tuple(RATES)


class Receipts(Watch):
    def __init__(self,policy,reference):
        super().__init__(policy,reference)
        self.receipts=[]

    def decide(self,state):
        d=super().decide(state)
        self.receipts.append(getattr(self.policy,"receipts",()))
        return d


def amounts(dist):
    return {(z.old,z.new):z.probability for z in dist.pairs}


def check_distributions(history,receipts,config):
    maximum=0.
    if len(history)!=len(receipts):
        raise ArithmeticError("missing root evidence")
    for (s,d,t,_),items in zip(history,receipts):
        if len(items)!=t.get("saved",0):
            raise ArithmeticError("missing saved query")
        for template,r in items:
            ref=_conditional_risk(s,template,config,18)
            a,b=amounts(r.distribution),amounts(ref.distribution)
            tv=sum(abs(a.get(k,0.)-b.get(k,0.)) for k in a.keys()|b.keys())/2
            maximum=max(maximum,tv)
            if tv>1e-9 or abs(r.expected_total-ref.expected_total)>1e-8:
                raise ArithmeticError("conditional law differs from fresh evaluation")
    return maximum


def arm(mode,c,n,planner_seed,rollouts,samples):
    limit = RATES[mode]*n
    if mode=="Z":
        return make_benchmark_policy("risk_joint_zero",c,seed=planner_seed,
                                     rollouts=rollouts,posterior_samples=samples),None
    if mode in ("fast","flow","wide"):
        return Incremental(c,limit=limit,seed=planner_seed),limit
    kind=dict(low="resume",high="resume",blow="both").get(mode,mode)
    return Transfer(c,mode=kind,limit=limit,seed=planner_seed),limit


def compare(a,b,strict):
    paths=lambda v:[x["plan"][:2] for x in v["trace"]]
    old,new=paths(b),paths(a)
    drift=int(new[:len(old)-1]!=old[:-1])
    if drift and strict:
        raise ArithmeticError("early action changed")
    ext=not drift and len(new)>len(old)
    gain=a["trace"][len(old)-1]["gain"] if ext else 0.
    if ext and gain<=0.:
        raise ArithmeticError("nonpositive extension")
    a.update(drift=drift,extends=int(ext),entry_gain=gain)


def episode(task):
    _,sc,top,ep,seed,planner_seed,graph_seed,_,rollouts,samples,_ = task
    state,c = make_scenario(top,sc,graph_seed=graph_seed)
    n = len(state.graph.logical_nodes)
    sim = SyntheticSimulator(c, initial_posterior_samples=samples)
    k = ep % len(ARMS)
    runs, caps, records = {}, {}, {}
    for mode in ARMS[k:]+ARMS[:k]:
        policy, caps[mode] = arm(mode,c,n,planner_seed,rollouts,samples)
        watch = Receipts(policy, mode=="Z")
        start = perf_counter()
        result = sim.run(state,watch,seed=seed)
        runs[mode] = result, watch.history, perf_counter()-start
        records[mode] = watch.receipts
    if any(run[0].initial_truth != runs["Z"][0].initial_truth for run in runs.values()):
        raise ArithmeticError("unpaired")
    cache, arms = {}, {}
    for mode in ARMS:
        run = runs[mode]
        a = evaluate(mode, run, c, cache, caps[mode])
        a.update(limit=caps[mode], late=int(a["missed"] and a["decisions"]>2),
                 early_stop=int(a["missed"] and a["decisions"]<=2),
                 hits=sum(t.get("template_hits",0) for t in a["trace"]),
                 updates=sum(t.get("updates",0) for t in a["trace"]))
        if mode!="Z":
            a["prefixes"] = check_prefixes(cache,run[1])
            if a["prefixes"]!=a["calls"]:
                raise ArithmeticError("unaudited prefix")
        annotate(a,run[0],cache,c)
        tv=check_distributions(run[1],records[mode],c)
        tr=a["trace"]
        a.update(saved=sum(t.get("saved",0) for t in tr),tv=tv,
                 complements=sum(b for t in tr for _,b in t.get("transfers",[])),
                 released=sum(t.get("released",0) for t in tr),held=tr[-1].get("bank",0))
        arms[mode] = a
    for u in ARMS[4:]:
        reference = {12:"flow",32:"fast",64:"wide"}[RATES[u]]
        compare(arms[u],arms[reference],u in ("held","resume","low","high"))
    if arms["held"]["extends"] or arms["held"]["j"]!=arms["fast"]["j"]:
        raise ArithmeticError("held control changed outcomes")
    return dict(topology=top,episode=ep,environment_seed=seed,planner_seed=planner_seed,
                graph_seed=graph_seed,first=ARMS[k],n=n,unique_states=len(cache),arms=arms)
