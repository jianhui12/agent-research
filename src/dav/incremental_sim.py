"""Synthetic paired timers. All cross-arm assertions and oracles run after timing."""
from time import perf_counter
from .budget_sim import Watch, evaluate
from .certificate_budget import BudgetPlanner
from .experiment_policies import make_benchmark_policy
from .incremental import Incremental
from .incremental_inference import CachedJoint
from .interruptible import Interruptible
from .scenarios import make_scenario
from .simulator import SyntheticSimulator
from .source_sim import check_prefixes


RATES = dict(Z=0,joint=32,jlow=12,j6=6,cert=32,clow=12,c6=6,index=32,view=32,
             reuse=32,fast=32,flow=12,wide=64,cwide=64,jcache=32)
ARMS = tuple(RATES)
EQUIVALENT = dict(index="cert",view="cert",reuse="cert",fast="cert",
                  flow="clow",wide="cwide",jcache="joint")


def arm(mode, c, n, planner_seed, rollouts, samples):
    limit = RATES[mode]*n
    if mode=="Z":
        return make_benchmark_policy("risk_joint_zero",c,seed=planner_seed,
                                     rollouts=rollouts,posterior_samples=samples),None
    if mode in ("joint","jlow","j6","jcache"):
        cls = CachedJoint if mode=="jcache" else BudgetPlanner
        return cls(c,mode="joint",limit=limit,seed=planner_seed),limit
    if mode in ("cert","clow","c6","cwide"):
        return Interruptible(c,limit=limit,seed=planner_seed),limit
    return Incremental(c,variant=mode if mode in ("index","view","reuse") else "fast",
                       limit=limit,seed=planner_seed),limit


def identical(candidate, reference):
    a, b = candidate, reference
    for key in ("j","error","blocked_loss","verify","recover","failed","harm",
                "rollbacks","wide_cost","calls","roots","batches","spent","decisions"):
        if a[key]!=b[key]:
            raise AssertionError(("episode mismatch",key,a[key],b[key]))
    for i,(x,y) in enumerate(zip(a["trace"],b["trace"])):
        for key in set(x)|set(y):
            if key not in ("updates","template_hits") and x.get(key)!=y.get(key):
                raise AssertionError(("step mismatch",i,key))


def episode(task):
    _,sc,top,ep,seed,planner_seed,graph_seed,_,rollouts,samples,_ = task
    state,c = make_scenario(top,sc,graph_seed=graph_seed)
    n = len(state.graph.logical_nodes)
    sim = SyntheticSimulator(c, initial_posterior_samples=samples)
    k = ep % len(ARMS)
    runs, caps = {}, {}
    for mode in ARMS[k:]+ARMS[:k]:
        policy, caps[mode] = arm(mode,c,n,planner_seed,rollouts,samples)
        watch = Watch(policy, mode=="Z")
        start = perf_counter()
        result = sim.run(state,watch,seed=seed)
        runs[mode] = result, watch.history, perf_counter()-start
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
        if mode in ("cert","clow","cwide","c6"):
            a["prefixes"] = check_prefixes(cache,run[1])
            if a["prefixes"]!=a["calls"]:
                raise ArithmeticError("unaudited prefix")
        arms[mode] = a
    for mode, ref in EQUIVALENT.items():
        identical(arms[mode],arms[ref])
        if any(x[1].selected_plan != y[1].selected_plan
               for x,y in zip(runs[mode][1],runs[ref][1])):
            raise AssertionError("different continuation or expected degradation")
    return dict(topology=top,episode=ep,environment_seed=seed,planner_seed=planner_seed,
                graph_seed=graph_seed,first=ARMS[k],n=n,unique_states=len(cache),arms=arms)
