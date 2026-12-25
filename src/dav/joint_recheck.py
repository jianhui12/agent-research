"""Price a new-output check after committing the best current recovery."""
from dataclasses import dataclass, replace

from .joint_actions import recovery_candidates, verify_successors
from .policy import feasible_candidates
from .recovery_risk import _operation_template
from .risk_joint_planner import RiskDecision, RiskJointPlanner, _order


@dataclass(frozen=True)
class RecheckEvidence:
    rule: str
    source: str
    direct_q: float
    current_net: float
    commit_probability: float
    available: tuple[str, ...]
    best_check: str | None
    blind_gain: float
    information_gain: float
    adjusted_q: float
    switched: bool


@dataclass(frozen=True)
class RecheckDecision(RiskDecision):
    recheck: RecheckEvidence | None = None


def last_check(state, version):
    versions = state.graph.versions
    left = state.budgets.verification_remaining - versions[version].verify_cost
    return not any(v != version and versions[v].verify_cost <= left
                   for v in feasible_candidates(state))


class RecheckPlanner(RiskJointPlanner):
    """Restricted V1R2 on a single root recovery, with a same-source retry."""
    def __init__(self, config, *, rule="joint", **kwargs):
        if rule not in ("blind", "reserve", "joint"):
            raise ValueError("unknown recheck rule")
        super().__init__(config, method="adaptive", parameter=0., **kwargs)
        self.rule = rule

    def _option(self, state, source):
        template = _operation_template(state, source, self.max_recovery_replays)
        self._charge_replays(template.replays)
        child = template.candidate
        pc = template.p_commit
        # A rollback produces no new version. Never attach a continuation
        # to the old graph or condition a retry on an unobservable truth.
        if child is None or not pc:
            return pc, (), None, 0., 0.
        node = state.graph.versions[source].node_id
        retry = child.current_version_id(node)
        if retry not in recovery_candidates(child):
            return pc, (), None, 0., 0.
        outputs = {child.current_version_id(t.logical_node_id) for t in self.config.targets}
        checks = tuple(sorted(v for v in feasible_candidates(child)
                              if v in outputs and v not in state.graph.versions))
        if self.rule == "reserve":
            return pc, checks, None, 0., 0.

        # One shared replay tree is valid only within this verification-only
        # subtree. _terminal_recovery conditions loss on each branch's evidence.
        cache = {}
        def best(s, loss):
            return min(loss, self._terminal_recovery(s, retry, cache, loss))

        self._visit()
        belief = self._belief(child.graph, child.observations)
        loss = self._loss(child, belief)
        blind = best(child, loss)
        best_q, check = blind, None
        if self.rule == "joint":
            for v in checks:
                values = []
                for prob, observed, _ in verify_successors(child, v, belief):
                    self._visit()
                    post = self._belief(observed.graph, observed.observations)
                    values.append((prob, best(observed, self._loss(observed, post))))
                q = self.config.lambda_v * child.graph.versions[v].verify_cost + self._mean(values)
                if q < best_q - 1e-12:
                    best_q, check = q, v
        return pc, checks, check, pc * (loss - blind), pc * (blind - best_q)

    evidence_class = RecheckEvidence

    def _evaluate(self, state, direct, plans):
        return self._option(state, direct.version_id), {}

    def _gate(self, switch, extra):
        return switch, extra

    def _decide_from_plans(self, state, plans, stop):
        d = super()._decide_from_plans(state, plans, stop)
        if d.action_kind != "verify" or not last_check(state, d.version_id):
            return d
        direct = min((p for p in plans if p.kind == "recover"), key=_order, default=None)
        if direct is None:
            return d
        option, extra = self._evaluate(state, direct, plans)
        pc, checks, check, blind, info = option
        q = direct.expected_total - blind - info
        tol = 1e-12 * max(1., abs(stop.expected_total))
        switch = (bool(checks) and q < stop.expected_total - tol
                  if self.rule == "reserve" else q < d.expected_total - tol)
        switch, extra = self._gate(switch, extra)
        evidence = self.evidence_class(
            self.rule, direct.version_id, direct.expected_total,
            min(stop.expected_total, direct.expected_total) - d.expected_total,
            pc, checks, check, blind, info, q, switch, **extra)
        if switch:
            # D refers to the first transaction only. The continuation is
            # priced here, never queued: a fresh decision follows execution.
            d = replace(d, action_kind="recover", reason="recover",
                        version_id=direct.version_id, expected_total=q,
                        selected_plan=replace(direct, expected_total=q),
                        expected_degradation=direct.expected_degradation,
                        recovery_depth=2 if self.rule != "reserve" else 1)
        d = replace(d, method="recheck_" + self.rule, cost_limit=None,
                    search_states=self.states, recovery_replays=self.replays)
        return RecheckDecision(**vars(d), recheck=evidence)
