"""Paired simulation of one terminal decision after a common Z prefix."""
import random
from time import perf_counter

from .benchmark import _commit_delta
from .experiment_policies import make_benchmark_policy
from .identifiability import solve, MODES, BOUNDS
from .joint_actions import execute_joint_action, JointAction, recover_successors
from .latent_state import ScenarioNoise, simulate_verification, advance_after_recovery
from .objective import evaluate_realized
from .scenarios import make_scenario
from .simulator import SyntheticSimulator


class Watch:
    def __init__(self, policy):
        self.policy = policy
        self.start = perf_counter()
        self.saved = None
        self.index = 0

    def decide(self, state):
        if self.saved is None and state.budgets.verification_remaining == 1:
            self.saved = (self.index,state,perf_counter()-self.start)
        self.index += 1
        return self.policy.decide(state)


def execute(root, c, choice, labels, noise):
    """Score a frozen plan. Only a reached check may reveal its label."""
    s = root.fork()
    info = dict(reject=0,checked=0,wide=0.,harmful=0,rollback=0,committed=0)
    if choice[0]=="stop":
        return s,labels,info
    u = choice[1]
    if choice[0]=="before":
        a,v,on_fail,on_pass = choice
        label = execute_joint_action(s,JointAction("verify",v),labels,noise).observation
        info.update(checked=1,label=label)
        u = on_fail if label=="fail" else on_pass
        if u is None:
            return s,labels,info

    # Sample potential events privately; discarded suffixes are never charged
    # or exposed. Synthetic event keys are invariant to path traversal order.
    t = s.fork()
    step = execute_joint_action(t,JointAction("recover",u),labels,noise)
    out = step.recovery
    if choice[0]=="probe":
        _,_,v,keep,i = choice
        events = out.events[:i]
        if len(events)==i and all(e.outcome=="succeeded" for e in events):
            view,hidden = t,step.truth
            if v not in hidden:
                # A later operation rolled back the transaction. Reconstruct
                # only the semantic observation on its successful prefix.
                _,view,ok,_ = next(r for r in recover_successors(s,u)
                                   if r[2].transaction_status=="committed")
                assert v in [e.new_version_id for e in ok.events[:i]]
                hidden = advance_after_recovery(view.graph,labels,ok,noise)
            label = simulate_verification(view.graph,v,hidden,noise)
            info.update(checked=1,label=label)
            price = view.graph.versions[v].verify_cost
            if label!=keep:
                s.budgets.spend_verification(price)
                s.budgets.spend_recovery(sum(e.cost for e in events))
                info["reject"]=1
                return s,labels,info
            t.budgets.spend_verification(price)

    if out.transaction_status=="rolled_back":
        info.update(rollback=1,wide=out.recovery_spent if len(out.affected)>=2 else 0.)
    else:
        delta=0.
        for target in c.targets:
            a = s.current_version_id(target.logical_node_id)
            b = t.current_version_id(target.logical_node_id)
            if a!=b:
                delta += target.error_loss*(step.truth[b]-labels[a])
        info.update(committed=1,harmful=int(delta>0))
    return t,step.truth,info


def metrics(s,c,truth,o,harmful,wide,rb,seconds):
    ok = all(s.is_usable(s.current_version_id(t.logical_node_id)) and
             not truth[s.current_version_id(t.logical_node_id)] for t in c.targets)
    return dict(j=o.total, error=o.error_loss, blocked=o.blocked_loss,
                verify=o.verification_cost,recover=o.recovery_cost,failed=int(not ok),
                harm=harmful, wide_cost=wide, rollbacks=rb, seconds=seconds)


def diagnostics(plans):
    # Choices have been frozen. Use the full joint law for offline scoring only.
    ref,exact,prices = plans["joint"]
    best = max(x for x,y in exact.values())
    report = {}
    eps = 1e-8
    for mode,(choice,opts,table) in plans.items():
        assert opts.keys()<=exact.keys()
        realized = exact[choice][0]
        row = dict(plan=choice,gain=realized,regret=best-realized,rank=opts[choice][0],
                   wrong_buy=int(choice[0] in ("before","probe") and ref[0] in ("stop","direct")),
                   missed=int(choice[0] in ("stop","direct") and ref[0] in ("before","probe")))
        if mode in BOUNDS or mode=="separator":
            assert opts.keys()==exact.keys() and prices.keys()==table.keys()
            bad = sum(not l-eps<=prices[k][0]<=h+eps for k,(l,h) in table.items())
            bad += sum(not l-eps<=exact[k][0]<=h+eps for k,(l,h) in opts.items())
            if bad:
                raise ArithmeticError(f"{mode}: {bad} uncovered intervals")
            lower,upper = opts[choice][0],max(x[1] for x in opts.values())
            if mode=="separator":
                gap=max(abs(lo-exact[k][0]) for k,(lo,hi) in opts.items())
                gap=max([gap]+[abs(l-prices[k][0]) for k,(l,h) in table.items()])
                row["point_error"]=gap
                assert gap<=eps
            row.update(width=sum(h-l for l,h in table.values())/max(1,len(table)),
                       probes=len(table),options=len(opts),uncovered=bad,
                       lower=lower,upper=upper,certificate=upper-lower,
                       excluded=sum(h<lower-eps for l,h in opts.values()),
                       at_point=sum(h-l<=eps for l,h in table.values()),
                       same_lift=sum((h-l) for (src,v),(l,h) in table.items()
                                     if ("before",v,src,src) in opts))
            assert best-realized<=row["certificate"]+eps
        report[mode]=row
    for a,b in zip(BOUNDS,BOUNDS[1:]):
        for j in (1,2):
            inner=plans[b][j]
            assert all(l-eps<=inner[k][0]<=inner[k][1]+eps and inner[k][1]<=h+eps
                       for k,(l,h) in plans[a][j].items())
    return report


def episode(task):
    _,sc,top,ep,seed,planner_seed,graph_seed,_,rollouts,posterior_samples,_ = task
    s,c = make_scenario(top,sc,graph_seed=graph_seed)
    z = make_benchmark_policy("risk_joint_zero",c,seed=planner_seed,rollouts=rollouts,
                              posterior_samples=posterior_samples)
    sim = SyntheticSimulator(c,initial_posterior_samples=posterior_samples)
    policy = Watch(z)
    result = sim.run(s,policy,seed=seed)
    elapsed = perf_counter()-policy.start
    n = len(result.steps)

    def counts(i):
        events=[x.recovery for x in result.steps[:i] if x.recovery]
        rb=[r for r in events if r.transaction_status=="rolled_back"]
        return (sum((_commit_delta(r,result,c) or 0)>0 for r in events),
                sum(r.recovery_spent for r in rb if len(r.affected)>=2),len(rb))

    base = metrics(result.final_state,c,result.final_truth,result.objective,*counts(n),elapsed)
    record=dict(topology=top,episode=ep,environment_seed=seed,planner_seed=planner_seed,
                graph_seed=graph_seed,eligible=policy.saved is not None,arms={"Z":base})
    if policy.saved is None:
        record["arms"].update({mode:dict(base) for mode in MODES})
        return record
    i,state,prefix=policy.saved
    record.update(prefix=i,prefix_seconds=prefix)
    plans,times={},{}
    for mode in MODES:
        start = perf_counter()
        plans[mode]=solve(state,c,mode)
        times[mode]=perf_counter()-start
    report=diagnostics(plans)
    # No label or environment RNG was passed to solve(). IDs in the shared
    # prefix are immutable and never reused by later committed versions.
    truth={v:result.final_truth[v] for v in state.graph.versions}
    rng=random.Random(seed)
    noise=ScenarioNoise([rng.getrandbits(64) for _ in range(3)][2])
    harm,wide,rb=counts(i)
    for mode in MODES:
        row=report[mode]
        start=perf_counter()
        final,hidden,info=execute(state,c,row["plan"],truth,noise)
        obj=evaluate_realized(final,c,hidden)
        total=prefix+times[mode]+(perf_counter()-start)
        log=metrics(final,c,hidden,obj,harm+info["harmful"],wide+info["wide"],rb+info["rollback"],total)
        assert log["verify"]<=sc.verification_budget and log["recover"]<=sc.recovery_budget
        record["arms"][mode]=dict(log,**row,terminal=info,solve_seconds=times[mode])
    return record
