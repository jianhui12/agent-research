"""只在最低成本建议立即恢复而风险策略拟先验证时评估信息价值。"""
from dataclasses import dataclass, replace

from .joint_actions import recovery_candidates
from .policy import feasible_candidates
from .risk_joint_planner import RiskDecision, RiskJointPlanner, RiskPlan, _choose_plan


@dataclass(frozen=True)
class TimingEvidence:
    rule: str
    proposed: RiskPlan
    fallback: RiskPlan
    fee: float
    remaining: float
    next_checks: int
    recovery_sources: tuple[str, ...]
    immediate_score: float
    gross_evsi: float
    continuation_gap: float
    net_value: float
    accepted: bool


@dataclass(frozen=True)
class TimingDecision(RiskDecision):
    timing: TimingEvidence | None = None


def information_value(plans, stop, proposal, fee):
    """按 Q+D 比较。常数后续方案虽在枚举时略去，仍可用不观察时的最优值补回。"""
    def score(plan):
        return plan.expected_total + plan.expected_degradation

    immediate = min([score(stop)] + [score(p) for p in plans if p.kind == "recover"])
    # 不改变首个验证点。验证费用独立于观测，只在计算毛价值时扣除。
    contingent = [score(p) - fee for p in plans
                  if p.kind == "verify" and p.version_id == proposal.version_id]
    posterior = min([immediate, *contingent])
    gross = immediate - posterior
    gap = score(proposal) - fee - posterior
    return immediate, gross, gap, immediate - score(proposal)


def accept(rule, net_value, next_checks):
    if rule == "value":
        return net_value > 1e-12
    if rule == "reserve":
        return next_checks > 0
    if rule == "both":
        return net_value > 1e-12 and next_checks > 0
    raise ValueError("unknown timing rule")


class TimingPlanner(RiskJointPlanner):
    def __init__(self, config, *, scope, rule, **kwargs):
        if scope not in ("defer", "full") or rule not in ("value", "reserve", "both"):
            raise ValueError("unsupported timing scope or rule")
        super().__init__(config, method="adaptive", parameter=.1, scope=scope, **kwargs)
        self.rule = rule

    def _decide_from_plans(self, state, plans, stop):
        original = super()._decide_from_plans(state, plans, stop)
        if original.minimum_cost_plan.kind != "recover" or original.action_kind != "verify":
            return original
        proposal = original.selected_plan
        fallback, _, _, direct_frontier = _choose_plan(
            plans, stop, "adaptive", self.parameter, scope="recover_only")
        v = proposal.version_id
        versions = state.graph.versions
        price = versions[v].verify_cost
        fee = self.config.lambda_v * price
        remaining = state.budgets.verification_remaining - price
        # 两个观测分支都只扣验证预算且排除已检查的版本，恢复源集合不变。
        next_checks = sum(u != v and versions[u].verify_cost <= remaining
                          for u in feasible_candidates(state))
        immediate, gross, gap, net = information_value(plans, stop, proposal, fee)
        allowed = accept(self.rule, net, next_checks)
        info = TimingEvidence(self.rule, proposal, fallback, fee, remaining, next_checks,
                              tuple(recovery_candidates(state)), immediate, gross, gap, net, allowed)
        if not allowed:
            original = replace(original, version_id=fallback.version_id,
                               action_kind="recover", reason="recover",
                               expected_total=fallback.expected_total,
                               expected_degradation=fallback.expected_degradation,
                               selected_plan=fallback, frontier=direct_frontier)
        return TimingDecision(**vars(original), timing=info)
