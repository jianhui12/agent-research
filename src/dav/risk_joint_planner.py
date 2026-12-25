"""Risk-sensitive rolling V1R1 with exact deterministic contingent plans.

Q is always the original expected terminal objective from the current state.
D is the expected positive increase in target loss from the single planned
recovery, including zero harm on rollback. Only the first action is executed.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

from .joint_actions import recovery_candidates, verify_successors
from .joint_planner import JointPlanner
from .policy import feasible_candidates
from .recovery_risk import _conditional_risk, _operation_template


@dataclass(frozen=True)
class RiskPlan:
    kind: str
    version_id: str | None
    expected_total: float
    expected_degradation: float
    # (label, recovery source or None for STOP); impossible labels omitted.
    continuation: tuple[tuple[str, str | None], ...] = ()


@dataclass(frozen=True)
class RiskDecision:
    version_id: str | None
    reason: str
    action_kind: str
    baseline_cost: float
    expected_total: float
    expected_degradation: float
    method: str
    parameter: float
    cost_limit: float | None
    minimum_cost_plan: RiskPlan
    selected_plan: RiskPlan
    frontier: tuple[RiskPlan, ...]
    search_states: int
    recovery_replays: int
    verification_depth: int = 1
    recovery_depth: int = 1
    scope: str = "full"


# For each minimum-Q action kind, list the permitted kinds after reranking.
# Missing keys freeze the entire original plan, including its continuation.
_SCOPES = {
    "verify_only": {"verify": ("verify",)},
    "recover_only": {"recover": ("recover",)},
    "within_kind": {"verify": ("verify",), "recover": ("recover",)},
    "defer": {"recover": ("recover", "verify")},
    "within_defer": {"verify": ("verify",), "recover": ("recover", "verify")},
}


def _key(value):
    # Numerically identical symmetric branches can differ by a few ulps.
    # Only comparisons use this precision, never expectations or logged data.
    return round(value, 12)


def _order(plan):
    return (_key(plan.expected_total), plan.kind != "stop", plan.kind, plan.version_id or "",
            tuple((label, v or "") for label, v in plan.continuation))


def _frontier(plans):
    """Discard dominated deterministic plans. Break exact ties reproducibly."""
    best = math.inf
    for plan in sorted(plans, key=lambda p: (_key(p.expected_total),
                                             _key(p.expected_degradation), _order(p))):
        if _key(plan.expected_degradation) < best:
            yield plan
            best = _key(plan.expected_degradation)


def _choose_plan(plans, stop, method, parameter, *, scope="full"):
    # STOP has D=0, so any plan no cheaper than STOP is dominated.
    tol = 1e-12 * max(1., abs(stop.expected_total))
    candidates = [stop, *(p for p in plans if p.expected_total < stop.expected_total - tol)]
    best = min(candidates, key=_order)
    if scope != "full":
        if method != "adaptive" or scope not in _SCOPES:
            raise ValueError("Unknown scope or non-adaptive scoped policy")
        # Restrict BEFORE dominance filtering. A forbidden action may dominate
        # the safest eligible action. Never reset the cost cap to a local Q*.
        allowed = _SCOPES[scope].get(best.kind)
        candidates = ([p for p in candidates if p.kind in allowed]
                      if allowed else [best])
    frontier = tuple(_frontier(candidates))
    limit = None
    if method == "eta":
        def score(p):
            return p.expected_total + parameter * p.expected_degradation
        chosen = min(frontier, key=lambda p: (_key(score(p)), _order(p)))
        if score(chosen) >= stop.expected_total - tol:
            chosen = stop
    else:
        gain = stop.expected_total - best.expected_total
        slack = parameter if method == "epsilon" else parameter * gain
        limit = min(stop.expected_total, best.expected_total + slack)
        chosen = min((p for p in frontier if _key(p.expected_total) <= _key(limit)),
                     key=lambda p: (_key(p.expected_degradation), _order(p)))
    if parameter == 0:
        chosen = best
    return chosen, best, limit, frontier


class RiskJointPlanner(JointPlanner):
    """One verification and one recovery per plan, with a shared root constraint."""

    def __init__(self, config, *, method, parameter, scope="full", max_factor_variables=18,
                 max_recovery_replays=4096, max_search_states=50000, max_total_replays=100000):
        if method not in ("eta", "epsilon", "adaptive"):
            raise ValueError("Expected eta, epsilon or adaptive")
        if scope != "full" and (scope not in _SCOPES or method != "adaptive"):
            raise ValueError("Scope must be full or a supported adaptive scope")
        if (type(parameter) not in (int, float) or not math.isfinite(parameter)
                or parameter < 0 or (method == "adaptive" and parameter >= 1)):
            raise ValueError("Expected nonnegative finite parameter; adaptive rho must be < 1")
        super().__init__(config, verification_depth=1, recovery_depth=1,
                         max_factor_variables=max_factor_variables,
                         max_recovery_replays=max_recovery_replays,
                         max_search_states=max_search_states, max_total_replays=max_total_replays)
        self.method, self.parameter = method, parameter
        self.scope = scope

    def _recoveries(self, state, templates):
        for template in templates:
            self._visit()
            risk = _conditional_risk(state, template, self.config, self.max_factor_variables)
            yield RiskPlan("recover", risk.version_id, risk.expected_total,
                           risk.distribution.expected_degradation)

    def _label_menu(self, v, prob, label, options):
        """Optional local record before single-recovery dominance pruning."""

    def _verify_plans(self, state, v, belief, templates):
        # Do not allocate epsilon independently on PASS and FAIL. Compare
        # all nondominated contingent pairs under one root-level constraint.
        branches = []
        for prob, child, label in verify_successors(state, v, belief):
            self._visit()
            loss = self._loss(child, self._belief(child.graph, child.observations))
            stop = RiskPlan("stop", None, loss, 0.)
            menu = [stop, *self._recoveries(child, templates)]
            self._label_menu(v, prob, label, menu)
            options = _frontier(menu)
            branches.append([(prob, label, plan) for plan in options])
        cost = self.config.lambda_v * state.graph.versions[v].verify_cost
        for combo in product(*branches):
            # Information cannot pay for itself when every possible
            # observation leads to the very same action. Direct recovery
            # or STOP then has identical risk and no verification cost.
            if len({a.version_id for _, _, a in combo}) == 1:
                continue
            self._visit()
            q = self._mean([(p, a.expected_total) for p, _, a in combo])
            d = self._mean([(p, a.expected_degradation) for p, _, a in combo])
            yield RiskPlan("verify", v, cost + q, d,
                           tuple((label, a.version_id) for _, label, a in combo))

    def decide(self, state):
        if state.recovery_semantics != "transactional":
            raise ValueError("Risk planning requires transactional recovery")
        self.states = self.replays = 0
        self._visit()
        belief = self._belief(state.graph, state.observations)
        stop = RiskPlan("stop", None, self._loss(state, belief), 0.)
        templates = []
        for v in recovery_candidates(state):
            template = _operation_template(state, v, self.max_recovery_replays)
            self._charge_replays(template.replays)
            templates.append(template)
        plans = list(self._recoveries(state, templates))
        if templates:
            for v in feasible_candidates(state):
                plans.extend(self._verify_plans(state, v, belief, templates))
        return self._finish(state, plans, stop, templates, belief)

    def _finish(self, state, plans, stop, templates, belief):
        """Expose the current root's templates without retaining state across decisions."""
        return self._decide_from_plans(state, plans, stop)

    def _decide_from_plans(self, state, plans, stop):
        """保留完整候选集供恢复时机比较，原有策略的排序与日志不变。"""
        selected, best, cap, frontier = _choose_plan(
            plans, stop, self.method, self.parameter, scope=self.scope)
        reason = selected.kind
        if selected.kind == "stop":
            reason = "no_positive_gain" if plans else "no_feasible_candidate"
            if best.kind != "stop":
                reason = "risk_stop"
        return RiskDecision(selected.version_id, reason, selected.kind, stop.expected_total,
                            selected.expected_total, selected.expected_degradation,
                            self.method, self.parameter, cap, best, selected, frontier,
                            self.states, self.replays, scope=self.scope)
