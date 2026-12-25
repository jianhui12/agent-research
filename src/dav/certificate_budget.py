"""Anytime rolling V1R1 under a shared per-episode variable-elimination limit."""
from types import SimpleNamespace

from .exact_belief import count_eliminations
from .joint_actions import recovery_candidates
from .objective import _partition
from .policy import feasible_candidates
from .recovery_risk import _conditional_risk, _operation_template
from .risk_joint_planner import RiskPlan
from .safe_screening import ScreenedPlanner, schedule


MODES = ("one", "two", "coin", "rescue", "early", "joint", "greedy")
RATE = 32


def allow_extra(mode, index, initial_stop, still_stop, count, gain, residual,
                remaining, reserve, price, rng):
    """No query of the unexpanded menu's actual values. First batch is common."""
    if not count:
        return True
    if mode == "one" or residual <= 1e-10:
        return False
    if mode == "two":
        return count == 1
    if mode == "coin":
        return rng.random() < .5
    if mode == "greedy":
        return True
    if initial_stop:
        return mode in ("rescue", "joint") and still_stop
    if mode not in ("early", "joint") or index >= 2 or count != 1:
        return False
    free = remaining-reserve
    return free >= price and residual*free >= price*(max(0., gain)+residual)


def active_sources(probe, templates, threshold, eps):
    """Same strict, tie-preserving two-label exclusion as v0.9.16."""
    top_fail = max(a for d,a,b in probe.rows.values())
    top_pass = max(d-b for d,a,b in probe.rows.values())
    keep = []
    for u, template in templates.items():
        d, lo, hi = probe.rows[u]
        if probe.possible[u] < threshold:
            continue
        if hi < top_fail-eps and d-lo < top_pass-eps:
            continue
        keep.append(template)
    return keep


class BudgetPlanner(ScreenedPlanner):
    """One instance per episode. Never restart inference to buy an extra batch."""

    def __init__(self, config, *, mode, limit, seed=0, **kwargs):
        super().__init__(config, order="lower", seed=seed, **kwargs)
        if mode not in MODES or type(limit) is not int or limit < 0:
            raise ValueError("invalid allocation mode or budget")
        self.mode = mode
        self.limit = self.remaining = limit
        self.index = 0

    def _charge(self):
        if self.remaining < 1:
            raise ArithmeticError("budget underflow")
        self.remaining -= 1

    def decide(self, state):
        if state.recovery_semantics != "transactional":
            raise ValueError("requires transactional recovery")
        self.states = self.replays = self.calls = self.extra = self.fallbacks = 0
        self.probes = []
        self.last = dict(before=self.remaining, roots=0, base=0, bounds=0, label=0,
                         used=0, first=None, gap1=None, blocked=False, forced=False,
                         truncated=False, buys=[])
        with count_eliminations(self._charge):
            decision = self._run(state)
        a = self.last
        a.update(after=self.remaining, calls=self.calls, strata=self.extra,
                 fallbacks=self.fallbacks, probes=len(self.probes))
        if a["before"]-a["after"] != a["base"]+a["bounds"]+a["label"]:
            raise ArithmeticError("unaccounted query")
        self.index += 1
        return decision

    def _template(self, state, u):
        return _operation_template(state, u, self.max_recovery_replays)

    def _root_risk(self, state, template):
        return _conditional_risk(state,template,self.config,self.max_factor_variables)

    def _run(self, state):
        a = self.last
        usable, _ = _partition(state, self.config)
        targets = {v for _, v in usable}
        sources = recovery_candidates(state)
        direct = len(targets)+len(sources)
        if self.remaining < direct:
            # No hidden computation. STOP is executable without any inference.
            # Q is filled only by the offline audit. Nonnegative cost gives a
            # coarse certificate from the maximum possible current target loss.
            cap = sum(max(t.error_loss,t.blocked_loss) for t in self.config.targets)
            a.update(forced=True, blocked=True, truncated=True, certificate=cap, residual=cap)
            return SimpleNamespace(action_kind="stop", version_id=None, reason="budget_stop",
                                   selected_plan=RiskPlan("stop", None, None, 0.),
                                   expected_total=None)
        self._visit()
        belief = self._belief(state.graph, state.observations)
        stop = RiskPlan("stop", None, self._loss(state, belief), 0.)
        templates, risks, plans = {}, {}, []
        for u in sources:
            t = self._template(state, u)
            self._charge_replays(t.replays)
            self._visit()
            r = self._root_risk(state,t)
            templates[u], risks[u] = t, r
            plans.append(RiskPlan("recover", u, r.expected_total,
                                  r.distribution.expected_degradation))
        a.update(roots=len(sources), base=a["before"]-self.remaining)
        if a["base"] != direct:
            raise ArithmeticError("root tariff changed")
        current = self._decide_from_plans(state, plans, stop)
        eps = 1e-9 * max(1., stop.expected_total, *(r.expected_total for r in plans))
        versions = set(feasible_candidates(state)) if risks else set()
        return self._prepare(state, belief, templates, plans, stop, direct, eps, current,
                             risks, targets, versions)

    def _prepare(self, state, belief, templates, plans, stop, direct, eps, current,
                 risks, targets, versions):
        a = self.last
        # Every probe needs one old joint and a cached or fresh marginal.
        width = len(versions)+len(versions-targets)
        if versions and self.remaining < width + direct:
            a.update(truncated=True, blocked=True, residual=current.expected_total,
                     certificate=current.expected_total+eps)
            return current
        if versions:
            left = self.remaining
            self.probes = list(self._bounds(state, belief, risks, stop))
            a["bounds"] = left-self.remaining
            if a["bounds"] != width:
                raise ArithmeticError("bound tariff changed")
            schedule(self.probes, "lower", self.rng)
        return self._search(state, belief, templates, plans, stop, direct, eps, current, risks, targets)

    def _search(self, state, belief, templates, plans, stop, direct, eps, current, risks, targets):
        a = self.last
        todo = list(self.probes)
        n = len(state.graph.logical_nodes)
        # Upper bound for next root + probe tables + one batch + its direct fallback.
        reserve = 4*(n+len(self.config.targets))+2*n
        while True:
            gain = stop.expected_total-current.expected_total
            todo = [p for p in todo if p.upper >= gain-eps]
            gap = max([0.] + [p.upper-gain for p in todo])
            if not todo:
                break
            probe = todo[0]
            active = active_sources(probe, templates, gain-eps, eps)
            price = 2*(len(active)+len(targets))
            if not allow_extra(self.mode, self.index, a["first"] == "stop",
                               current.action_kind == "stop", a["used"], gain,
                               gap, self.remaining, reserve, price, self.rng):
                break
            # Verify leaves the direct menu and the observable target set intact.
            # Never finance a test by spending the cost of honoring its continuation.
            if self.remaining < price+direct:
                a["blocked"] = True
                break
            todo.pop(0)
            left = self.remaining
            plans.extend(self._verify_plans(state, probe.version, belief, active))
            paid = left-self.remaining
            if paid > price or self.remaining < direct:
                raise ArithmeticError("continuation reserve lost")
            a["label"] += paid
            a["used"] += 1
            a["buys"].append((probe.version, paid, price, direct, self.remaining))
            current = self._decide_from_plans(state, plans, stop)
            if a["used"] == 1:
                post = stop.expected_total-current.expected_total
                a.update(first=current.action_kind,
                         gap1=max([0.] + [p.upper-post for p in todo]))
        a.update(residual=gap, certificate=gap+eps)
        return current
