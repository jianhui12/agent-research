"""Paired simulations. All exact oracle and potential checks are post-timing."""
from time import perf_counter
from .budget_sim import Watch, evaluate
from .experiment_policies import make_benchmark_policy
from .incremental import Incremental
from .scenarios import make_scenario
from .simulator import SyntheticSimulator
from .source_sim import check_prefixes
from .terminal import Terminal

RATES = dict(Z=0,fast=32,flow=12,wide=64,tables=32,tlow=12,share=32,zero=32,
             terminal=32,low=12,high=64,leaf=32)
ARMS = tuple(RATES)


def arm(mode,c,n,planner_seed,rollouts,samples):
    limit = RATES[mode]*n
    if mode=="Z":
        return make_benchmark_policy("risk_joint_zero",c,seed=planner_seed,
                                     rollouts=rollouts,posterior_samples=samples),None
    if mode in ("fast","flow","wide"):
        return Incremental(c,limit=limit,seed=planner_seed),limit
    strategy = dict(low="terminal",high="terminal",tlow="tables").get(mode,mode)
    return Terminal(c,strategy=strategy,limit=limit,seed=planner_seed),limit


def annotate(a, result, cache, config):
    # W is the prior plan's more conservative, executable child value.
    # W-q captures the slack actually converted by subsequent replanning.
    path = ()
    parent = None
    credit = dict(verify=0.,commit=0.,rollback=0.)
    noise = 0.
    tr = a["trace"]
    for i,t in enumerate(tr):
        ref = cache[path]
        stop = ref.result.baseline_cost
        direct = stop-max(ref.direct.values())
        if t.get("floor",0.) > t["zq"]+1e-8:
            raise ArithmeticError("floor excludes feasible full V1R1")
        if t.get("terminal_gap",float("inf"))+1e-8<t["regret"]:
            raise ArithmeticError("terminal bound below local regret")
        if i:
            step = result.steps[i-1]
            if step.recovery is None:
                kind = "verify"
                if t["forced"]:
                    raise ArithmeticError("missing direct reserve")
                fee = config.lambda_v*(step.budget_before.verification_remaining-
                                       step.budget_after.verification_remaining)
                w = stop-t["carry"]
                if direct>w+1e-8:
                    raise ArithmeticError("unavailable promised source")
            else:
                kind = "rollback" if step.recovery.transaction_status=="rolled_back" else "commit"
                fee = config.lambda_r*step.recovery.recovery_spent
                w = stop
            if w+1e-8<t["q"]:
                raise ArithmeticError("rolling value exceeds fallback")
            t.update(incoming=kind,credit=w-t["q"],innovation=fee+w-parent["q"])
            noise += t["innovation"]
            credit[kind] += t["credit"]
        parent = t
        path += ((t["plan"][0],t["plan"][1]),)
    noise += a["error"]+a["blocked_loss"]-tr[-1]["q"]
    if abs(tr[0]["q"]-sum(credit.values())+noise-a["j"])>1e-7:
        raise ArithmeticError("realized decomposition")
    a.update(initial_q=tr[0]["q"],innovation=noise,credit=sum(credit.values()),
             verify_credit=credit["verify"],commit_credit=credit["commit"],
             rollback_credit=credit["rollback"],partial=sum(t.get("partial",0) for t in tr),
             cuts=sum(t.get("early_cut",0) for t in tr),last_status=tr[-1].get("stop_status"),
             openings=sum(t.get("opened",0) for t in tr),
             gaps=sum(t.get("terminal_gap",0) for t in tr),
             initial_gap=tr[0].get("terminal_gap"),initial_floor=tr[0].get("floor"))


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
        if mode!="Z":
            a["prefixes"] = check_prefixes(cache,run[1])
            if a["prefixes"]!=a["calls"]:
                raise ArithmeticError("unaudited prefix")
        annotate(a,run[0],cache,c)
        arms[mode] = a
    return dict(topology=top,episode=ep,environment_seed=seed,planner_seed=planner_seed,
                graph_seed=graph_seed,first=ARMS[k],n=n,unique_states=len(cache),arms=arms)
