"""One synthetic task, independent online decisions, then a shared offline oracle."""
from time import perf_counter

from .benchmark import _commit_delta
from .certificate_budget import BudgetPlanner, MODES, RATE
from .exact_belief import count_eliminations
from .experiment_policies import make_benchmark_policy
from .scenarios import make_scenario
from .screening_sim import Oracle, audit, signature, TOL
from .simulator import SyntheticSimulator


ARMS = ("Z", *MODES)


class Watch:
    def __init__(self, policy, reference):
        self.policy = policy
        self.reference = reference
        self.history = []
        self.total = 0

    def charge(self):
        self.total += 1

    def decide(self, state):
        if self.reference:
            before = self.total
            with count_eliminations(self.charge):
                decision = self.policy.decide(state)
            info = dict(spent=self.total-before, forced=False, truncated=False,
                        blocked=False, residual=0., certificate=0., first=None)
            probes = ()
        else:
            decision = self.policy.decide(state)
            info = self.policy.last
            info["spent"] = info["before"]-info["after"]
            probes = self.policy.probes
        self.history.append((state, decision, info, probes))
        return decision


def evaluate(mode, run, config, cache, limit):
    result, history, seconds = run
    if result.stop_decision is None:
        raise ArithmeticError("unexpected step cap")
    path, trace = (), []
    previous = None
    checked = 0
    for i, (state, decision, item, probes) in enumerate(history):
        if path not in cache:
            cache[path] = Oracle(config, state)
        ref = cache[path]
        z = ref.result
        if mode == "Z":
            if decision.selected_plan != z.selected_plan:
                raise ArithmeticError("reference changed")
            item.update(calls=ref.calls, used=len(ref.values), roots=len(ref.direct)-1)
        elif not item["truncated"]:
            _, cells = audit(ref, decision, probes, item["certificate"])
            checked += cells
        q = z.baseline_cost if item["forced"] else decision.expected_total
        gain = z.baseline_cost-q
        regret = q-z.expected_total
        if not -TOL <= regret <= item["certificate"]+TOL:
            raise ArithmeticError("local regret certificate")
        continuation = 0.
        if previous is not None and previous.action_kind == "verify":
            label = result.steps[i-1].observation
            u = dict(previous.selected_plan.continuation)[label]
            continuation = ref.direct[u]
            if item["forced"]:
                raise ArithmeticError("unfunded verification")
        # Every direct continuation remains in the next state's menu.
        if gain < continuation-TOL:
            raise ArithmeticError("lost continuation")
        item.update(plan=signature(decision), z=signature(z)[:2], q=q, zq=z.expected_total,
                    gain=gain, carry=continuation, regret=max(0.,regret),
                    different=signature(decision)[:2] != signature(z)[:2])
        trace.append(item)
        path += ((decision.action_kind, decision.version_id),)
        previous = decision

    def total(key):
        return sum(t.get(key,0) for t in trace)
    spent = total("spent")
    if mode != "Z" and (spent > limit or trace[-1]["after"] != limit-spent):
        raise ArithmeticError("episode ledger")
    events = [x.recovery for x in result.steps if x.recovery]
    rb = [r for r in events if r.transaction_status == "rolled_back"]
    o = result.objective
    miss = int(trace[-1]["regret"] > TOL)
    return dict(j=o.total, error=o.error_loss, blocked_loss=o.blocked_loss,
                verify=o.verification_cost, recover=o.recovery_cost, failed=int(not result.success),
                seconds=seconds, harm=sum((_commit_delta(r,result,config) or 0)>0 for r in events),
                rollbacks=len(rb), wide_cost=sum(r.recovery_spent for r in rb if len(r.affected)>=2),
                calls=total("calls"), roots=total("roots"), batches=total("used"),
                spent=spent, unused=None if mode=="Z" else limit-spent,
                decisions=len(trace), trace=trace, checked=checked, forced=total("forced"),
                short=total("blocked"), truncated=total("truncated"), missed=miss,
                hit=sum(t["first"]=="stop" and t["plan"][0]!="stop" for t in trace),
                attempts=sum(t["first"]=="stop" and t["used"]>1 for t in trace),
                changed=total("different"), first=int(trace[0]["different"]),
                early_diff=int(any(t["different"] for t in trace[:2])),
                early=sum(t["regret"] for t in trace[:2]), regret=total("regret"),
                certificate=total("certificate"), start_gain=trace[0]["gain"],
                later=sum(t["gain"]-t["carry"] for t in trace[1:]))


def episode(task):
    _, sc, top, ep, seed, planner_seed, graph_seed, _, rollouts, samples, _ = task
    s, c = make_scenario(top, sc, graph_seed=graph_seed)
    sim = SyntheticSimulator(c, initial_posterior_samples=samples)
    limit = RATE*len(s.graph.logical_nodes)
    runs = {}
    k = ep % len(ARMS)
    for mode in ARMS[k:]+ARMS[:k]:
        policy = (make_benchmark_policy("risk_joint_zero", c, seed=planner_seed,
                                        rollouts=rollouts, posterior_samples=samples)
                  if mode == "Z" else BudgetPlanner(c, mode=mode, limit=limit, seed=planner_seed))
        watch = Watch(policy, mode=="Z")
        start = perf_counter()
        result = sim.run(s, watch, seed=seed)
        runs[mode] = result, watch.history, perf_counter()-start
    cache = {}
    arms = {m:evaluate(m, runs[m], c, cache, limit) for m in ARMS}
    if any(run[0].initial_truth != runs["Z"][0].initial_truth for run in runs.values()):
        raise ArithmeticError("not paired")
    return dict(topology=top, episode=ep, environment_seed=seed, planner_seed=planner_seed,
                graph_seed=graph_seed, first=ARMS[k], limit=limit, unique_states=len(cache), arms=arms)
