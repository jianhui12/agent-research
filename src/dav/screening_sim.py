"""Paired execution and separate, post-timing exact audits for rolling DAV."""
from collections import defaultdict
from time import perf_counter

from .benchmark import _commit_delta
from .experiment_policies import make_benchmark_policy
from .risk_joint_planner import RiskJointPlanner
from .safe_screening import VARIANTS, make_policy
from .scenarios import make_scenario
from .simulator import SyntheticSimulator

ARMS = ("Z", *VARIANTS)
TOL = 1e-8


def signature(d):
    return d.action_kind, d.version_id, d.selected_plan.continuation


class Oracle(RiskJointPlanner):
    """Unscreened Z on the very same history, never consulted during simulation."""

    def __init__(self, config, state):
        super().__init__(config, method="adaptive", parameter=0.)
        self.values = defaultdict(lambda: defaultdict(dict))
        self.direct = {None: 0.}
        self.calls = 0
        self.result = self.decide(state)

    def _label_menu(self, v, prob, label, options):
        self.calls += len(options)-1
        for p in options:
            self.values[v][label][p.version_id] = prob*(options[0].expected_total-p.expected_total)

    def _finish(self, state, plans, stop, templates, belief):
        self.direct.update({p.version_id: stop.expected_total-p.expected_total
                            for p in plans if p.kind == "recover"})
        return super()._finish(state, plans, stop, templates, belief)


def audit(oracle, decision, probes, certificate):
    if {p.version for p in probes} != oracle.values.keys():
        raise AssertionError("different feasible probes")
    checked = 0
    for p in probes:
        if p.rows.keys() != oracle.direct.keys():
            raise AssertionError("different feasible sources")
        fail = oracle.values[p.version].get("fail", {})
        passed = oracle.values[p.version].get("pass", {})
        for u, (d, a, b) in p.rows.items():
            x = fail.get(u, 0.)
            if not (a-TOL <= x <= b+TOL and abs(d-oracle.direct[u]) <= TOL
                    and abs(d-x-passed.get(u, 0.)) <= TOL):
                raise ArithmeticError("source interval missed")
            checked += u is not None
        direct = max(oracle.direct.values())
        value = max(direct, max(fail.values(), default=0.) +
                    max(passed.values(), default=0.) - p.fee)
        if not p.lower-TOL <= value <= max(direct, p.upper)+TOL:
            raise ArithmeticError("probe interval missed")
    regret = decision.expected_total - oracle.result.expected_total
    if not -TOL <= regret <= certificate+TOL:
        raise ArithmeticError("decision certificate violated")
    return max(0., regret), checked


class Capture:
    def __init__(self, policy):
        self.policy = policy
        self.history = []

    def decide(self, state):
        d = self.policy.decide(state)
        # The simulator already isolated this decision's observable state.
        self.history.append((state, d, getattr(self.policy, "probes", ()),
            getattr(self.policy, "calls", 0), getattr(self.policy, "extra", 0),
            getattr(self.policy, "fallbacks", 0), len(getattr(self.policy, "expanded", ())),
            getattr(self.policy, "certificate", 0.), getattr(self.policy, "residual", 0.)))
        return d


def evaluate(mode, run, config, oracle_cache):
    result, history, seconds = run
    if result.stop_decision is None:
        raise ArithmeticError("simulator step cap")
    path, trace = (), []
    calls = extra = fallbacks = batches = screened = checked = roots = 0
    for i, (state, d, probes, count, aux, fallback, used, cert, residual) in enumerate(history):
        # One graph and fixed exogenous noise per task. An executed action
        # prefix therefore identifies the observable state within this task.
        if path not in oracle_cache:
            oracle_cache[path] = Oracle(config, state)
        ref = oracle_cache[path]
        roots += len(ref.direct)-1
        if mode == "Z":
            count, used = ref.calls, len(ref.values)
            reg = 0.
        else:
            reg, cells = audit(ref, d, probes, cert)
            checked += cells
            limit = VARIANTS[mode][1]
            if limit is not None and used > limit:
                raise ArithmeticError("query budget exceeded")
        if mode == "Z" or VARIANTS[mode][1] is None:
            if d.selected_plan != ref.result.selected_plan:
                raise ArithmeticError("full-budget plan mismatch")
        if count > ref.calls:
            raise ArithmeticError("too many conditional calls")
        calls += count
        extra += aux
        batches += used
        fallbacks += fallback
        screened += len(ref.values)-used
        trace.append(dict(plan=signature(d), q=d.expected_total, zq=ref.result.expected_total,
                          changed=signature(d) != signature(ref.result),
                          regret=reg, certificate=cert, residual=residual,
                          used=used, probes=len(ref.values), calls=count, full=ref.calls))
        path += ((d.action_kind, d.version_id),)

    events = [x.recovery for x in result.steps if x.recovery]
    rb = [r for r in events if r.transaction_status == "rolled_back"]
    o = result.objective
    return dict(j=o.total, error=o.error_loss, blocked=o.blocked_loss, verify=o.verification_cost,
                recover=o.recovery_cost, failed=int(not result.success), seconds=seconds,
                harm=sum((_commit_delta(r,result,config) or 0)>0 for r in events),
                rollbacks=len(rb), wide_cost=sum(r.recovery_spent for r in rb if len(r.affected)>=2),
                calls=calls, extra=extra, fallbacks=fallbacks, batches=batches, skipped=screened,
                roots=roots, checked=checked, decisions=len(trace), trace=trace,
                regret=sum(t["regret"] for t in trace), certificate=sum(t["certificate"] for t in trace),
                changed=sum(t["changed"] for t in trace),
                unresolved=sum(t["residual"] > TOL for t in trace))


def episode(task):
    _, sc, top, ep, seed, planner_seed, graph_seed, _, rollouts, samples, _ = task
    s, c = make_scenario(top, sc, graph_seed=graph_seed)
    sim = SyntheticSimulator(c, initial_posterior_samples=samples)
    runs = {}
    # Cyclic rotation balances leading and trailing positions by topology.
    k = ep % len(ARMS)
    for mode in ARMS[k:] + ARMS[:k]:
        policy = (make_benchmark_policy("risk_joint_zero", c, seed=planner_seed,
                                       rollouts=rollouts, posterior_samples=samples)
                  if mode == "Z" else make_policy(c, mode, planner_seed))
        watch = Capture(policy)
        start = perf_counter()
        result = sim.run(s, watch, seed=seed)
        runs[mode] = result, watch.history, perf_counter()-start
    cache = {}
    arms = {m: evaluate(m, runs[m], c, cache) for m in ARMS}
    for m in ARMS:
        if runs[m][0].initial_truth != runs["Z"][0].initial_truth:
            raise AssertionError("not paired")
        if m != "Z" and VARIANTS[m][1] is None:
            for key in ("j", "error", "blocked", "verify", "recover", "failed",
                        "harm", "rollbacks", "wide_cost", "decisions"):
                if arms[m][key] != arms["Z"][key]:
                    raise AssertionError("different realization")
    return dict(topology=top, episode=ep, environment_seed=seed, planner_seed=planner_seed,
                graph_seed=graph_seed, first=ARMS[k], unique_states=len(cache), arms=arms)
