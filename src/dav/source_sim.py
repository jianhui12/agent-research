"""Fixed paths per arm. Reference and prefix diagnostics only after timing."""
from time import perf_counter
from math import inf

from .budget_sim import Watch, evaluate
from .certificate_budget import BudgetPlanner, RATE
from .experiment_policies import make_benchmark_policy
from .interruptible import Interruptible, ORDERS
from .scenarios import make_scenario
from .simulator import SyntheticSimulator


ARMS = ("Z","joint","jlow","rescue","rlow","atomic","serial","random","cert","clow")
LOW = 12
PARTIAL = (*ORDERS, "clow")


def arm(mode, c, n, planner_seed, rollouts, samples):
    limit = (LOW if mode in ("jlow","rlow","clow") else RATE)*n
    if mode == "Z":
        z = make_benchmark_policy("risk_joint_zero", c, seed=planner_seed, rollouts=rollouts,
                                  posterior_samples=samples)
        return z, None
    if mode in PARTIAL:
        order = "cert" if mode=="clow" else mode
        return Interruptible(c, ordering=order, seed=planner_seed, limit=limit), limit
    kind = dict(jlow="joint",rlow="rescue").get(mode, mode)
    return BudgetPlanner(c, mode=kind, limit=limit, seed=planner_seed), limit


def check_prefixes(cache, history):
    """Independent pair enumeration and direct checks against offline exact values."""
    path = ()
    count = 0
    for state, d, t, probes in history:
        ref = cache[path]
        path += ((d.action_kind,d.version_id),)
        if t["truncated"]:
            continue
        index = {p.version:p for p in probes}
        solved = {v:{None:0.} for v in index}
        upper = {v:p.upper for v,p in index.items()}
        g = max(ref.direct.values())
        full = ref.result.baseline_cost-ref.result.expected_total
        previous = max(0., max(upper.values(),default=-inf)-g)
        for v,u,x in t["cells"]:
            a = solved[v]
            if u in a or abs(x-ref.values[v].get("fail",{}).get(u,0.))>1e-8:
                raise ArithmeticError("duplicate or inaccurate source")
            a[u] = x
            b = index[v]
            cap = -inf
            for i,(_,lo,hi) in b.rows.items():
                for j,(direct,l,h) in b.rows.items():
                    if i==j:
                        continue
                    pair = a.get(i,hi)+direct-a.get(j,l)-b.fee
                    if i in a and j in a:
                        g = max(g, pair)
                    else:
                        cap = max(cap,pair)
            upper[v] = cap
            gap = max(0.,max(upper.values())-g)
            if not full-g <= gap+1e-8 or gap > previous+1e-8:
                raise ArithmeticError("invalid prefix certificate")
            previous = gap
            count += 1
        if abs(g-t["gain"])>1e-8 or abs(previous-t["residual"])>1e-8:
            raise ArithmeticError("final partial value mismatch")
        if d.action_kind=="verify":
            v = d.version_id
            choices = dict(d.selected_plan.continuation)
            if any(u not in solved[v] for u in choices.values()):
                raise ArithmeticError("unpaid continuation")
            payoff = sum(ref.values[v][label][u] for label,u in choices.items())-index[v].fee
            if abs(payoff-t["gain"])>1e-8:
                raise ArithmeticError("selected value mismatch")
    return count


def episode(task):
    _,sc,top,ep,seed,planner_seed,graph_seed,_,rollouts,samples,_ = task
    state, c = make_scenario(top, sc, graph_seed=graph_seed)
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
                 early_stop=int(a["missed"] and a["decisions"]<=2))
        if mode in PARTIAL:
            a.update(prefixes=check_prefixes(cache,run[1]),
                     unfinished=sum(t.get("unfinished",0) for t in a["trace"]),
                     live=sum(t.get("live",0) for t in a["trace"]))
            if a["prefixes"]!=a["calls"]:
                raise ArithmeticError("unaudited source")
        arms[mode] = a
    return dict(topology=top,episode=ep,environment_seed=seed,planner_seed=planner_seed,
                graph_seed=graph_seed,first=ARMS[k],n=n,unique_states=len(cache),arms=arms)
