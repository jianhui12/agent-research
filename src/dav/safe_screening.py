"""Safe query scheduling for rolling, risk-neutral, transactional V1R1."""
from collections import defaultdict
from dataclasses import dataclass
import math
import random

import numpy as np

from .exact_belief import ExactLimitExceeded
from .identifiability import tail_bounds
from .joint_actions import recovery_candidates
from .objective import _partition
from .policy import feasible_candidates
from .recovery_risk import _conditional_risk, _operation_template
from .risk_joint_planner import RiskJointPlanner, RiskPlan

# order, maximum full-probe batches per decision, old-loss conditioning, source screening
VARIANTS = {
    "mass":   ("upper", None, False, False),
    "strata": ("upper", None, True, False),
    "safe":   ("upper", None, True, True),
    "rand1":  ("random", 1, True, False),
    "upper1": ("upper", 1, True, False),
    "lower1": ("lower", 1, True, False),
    "upper2": ("upper", 2, True, False),
}


@dataclass(frozen=True)
class Probe:
    version: str
    fee: float
    lower: float  # includes option to bypass the probe
    upper: float  # excludes bypass and identical continuations
    rows: dict    # source -> (direct gain, fail lower, fail upper)
    possible: dict  # upper bound on distinct-source plans involving source


def envelope(v, fee, rows):
    """STOP has key None and zero gain. A single source cannot be used twice."""
    bound = {u: -math.inf for u in rows}
    low = max(d for d, _, _ in rows.values())
    for u, (_, a, b) in rows.items():
        for w, (d, c, e) in rows.items():
            if u == w:
                continue
            low = max(low, a + d - e - fee)
            high = b + d - c - fee
            bound[u] = max(bound[u], high)
            bound[w] = max(bound[w], high)
    return Probe(v, fee, low, max(bound.values()), rows, bound)


def _old_event(state, config, belief, v):
    """P(old terminal loss=o, E_v=1); integrate out o before deciding."""
    usable, blocked = _partition(state, config)
    axes, joint = belief.joint_probabilities([v, *(u for _, u in usable)])
    fixed = [t.blocked_loss for t in blocked]
    result = defaultdict(float)
    for bits, weight in np.ndenumerate(joint):
        if weight and bits[axes.index(v)]:
            loss = math.fsum(fixed + [t.error_loss for t, u in usable if bits[axes.index(u)]])
            result[loss] += float(weight)
    return result


def _law(risk, separate):
    """Commit subprobabilities of the loss difference, optionally by old loss."""
    law = defaultdict(lambda: defaultdict(float))
    for pair in risk.distribution.pairs:
        o = pair.old if separate else None
        law[o][pair.old - pair.new] += pair.probability
    # A rollback is identity and independent of the semantic outcome. Its
    # mass in each old-loss group is (1-p)*P(old=o), not (1-p)*P(D=0,o).
    for row in law.values():
        zero = row[0.] - (1 - risk.p_commit) * math.fsum(row.values())
        if zero < -1e-10:
            raise ArithmeticError("invalid rollback mass")
        row[0.] = max(0., zero)
    return law


def fail_interval(law, event, p, mean, cost, sen, spe, pi):
    """Tail integrals already include p. Flip interval for an inverse test."""
    q = sen*pi + (1-spe)*(1-pi)
    base = (1-spe)*mean - q*cost
    j = sen+spe-1
    low = high = 0.
    for o, row in law.items():
        a, b = tail_bounds(row, p*event.get(o, 0.))
        low += a
        high += b
    return base + min(j*low, j*high), base + max(j*low, j*high)


def schedule(probes, order, rng):
    if order == "random":
        rng.shuffle(probes)
    elif order == "upper":
        probes.sort(key=lambda r: (-r.upper, -r.lower, r.version))
    elif order == "lower":
        probes.sort(key=lambda r: (-r.lower, -r.upper, r.version))
    else:
        raise ValueError("unknown priority")


class ScreenedPlanner(RiskJointPlanner):
    """Return Z's first action at full budget. Frontier is evaluated subset only."""

    def __init__(self, config, *, order="upper", batches=None, strata=True,
                 sources=True, seed=0, **limits):
        super().__init__(config, method="adaptive", parameter=0., **limits)
        if batches is not None and (type(batches) is not int or batches < 0):
            raise ValueError("batches must be None or a nonnegative integer")
        self.order, self.batches = order, batches
        self.strata, self.sources = strata, sources
        self.rng = random.Random(seed)

    def _label_menu(self, v, prob, label, options):
        self.calls += len(options)-1

    def _bounds(self, state, belief, risks, stop):
        flat = {u: _law(r, False) for u, r in risks.items()}
        laws = {u: _law(r, True) for u, r in risks.items()} if self.strata else None
        for v in feasible_candidates(state):
            article = state.graph.versions[v]
            pi = belief.marginal(v)
            event, table = {None: pi}, flat
            if self.strata:
                self.extra += 1
                try:
                    event = _old_event(state, self.config, belief, v)
                    table = laws
                except ExactLimitExceeded:
                    # Optional tightening only; never suppress a Z limit error.
                    self.fallbacks += 1
            rows = {None: (0., 0., 0.)}
            for u, r in risks.items():
                cost = self.config.lambda_r*r.expected_recovery_cost
                d = stop.expected_total - r.expected_total
                lo, hi = fail_interval(table[u], event, r.p_commit, d+cost, cost,
                                       article.verifier_sensitivity,
                                       article.verifier_specificity, pi)
                rows[u] = (d, lo, hi)
            yield envelope(v, self.config.lambda_v*article.verify_cost, rows)

    def decide(self, state):
        if state.recovery_semantics != "transactional":
            raise ValueError("requires transactional recovery")
        self.states = self.replays = 0
        self.calls = self.extra = self.fallbacks = 0
        self._visit()
        belief = self._belief(state.graph, state.observations)
        stop = RiskPlan("stop", None, self._loss(state, belief), 0.)
        templates, risks, plans = {}, {}, []
        for u in recovery_candidates(state):
            t = _operation_template(state, u, self.max_recovery_replays)
            self._charge_replays(t.replays)
            self._visit()
            r = _conditional_risk(state, t, self.config, self.max_factor_variables)
            templates[u], risks[u] = t, r
            plans.append(RiskPlan("recover", u, r.expected_total,
                                  r.distribution.expected_degradation))
        probes = list(self._bounds(state, belief, risks, stop)) if risks else []
        schedule(probes, self.order, self.rng)
        self.probes = probes
        self.expanded = {}
        self.pending = []
        best = min([stop.expected_total] + [r.expected_total for r in plans])
        eps = 1e-9 * max(1., stop.expected_total, *(r.expected_total for r in plans))
        for probe in probes:
            threshold = stop.expected_total - best - eps
            if probe.upper < threshold:
                continue
            if self.batches is not None and len(self.expanded) >= self.batches:
                self.pending.append(probe.upper)
                continue
            active = templates
            if self.sources:
                top_fail = max(a for d,a,b in probe.rows.values())
                top_pass = max(d-b for d,a,b in probe.rows.values())
                active = {}
                for u, t in templates.items():
                    d, lo, hi = probe.rows[u]
                    if probe.possible[u] < threshold:
                        continue
                    if hi < top_fail-eps and d-lo < top_pass-eps:
                        continue
                    active[u] = t
            v = probe.version
            self.expanded[v] = tuple(active)
            for plan in self._verify_plans(state, v, belief, list(active.values())):
                plans.append(plan)
                best = min(best, plan.expected_total)
        decision = self._decide_from_plans(state, plans, stop)
        gain = stop.expected_total - decision.expected_total
        self.residual = max([0.] + [u-gain for u in self.pending])
        self.tolerance = eps
        self.certificate = self.residual + eps
        return decision


def make_policy(config, variant, seed):
    order, budget, strata, sources = VARIANTS[variant]
    return ScreenedPlanner(config, order=order, batches=budget, strata=strata,
                           sources=sources, seed=seed)
