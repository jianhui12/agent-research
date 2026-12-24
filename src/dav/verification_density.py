"""按每单位验证预算带来的净收益排序，保留 Z 的动作类别。"""
from dataclasses import replace
from math import inf

from .risk_joint_planner import RiskJointPlanner, _key, _order


def by_density(plans, stop, original, versions):
    if original.kind != "verify":
        return original
    direct = min([stop, *(p for p in plans if p.kind == "recover")], key=_order)

    def rank(plan):
        cost = versions[plan.version_id].verify_cost
        gain = direct.expected_total - plan.expected_total
        return (-_key(gain / cost) if cost else -inf, _order(plan))

    eligible = (p for p in plans if p.kind == "verify"
                and _key(p.expected_total) < _key(direct.expected_total))
    return min(eligible, key=rank, default=original)


class VerificationDensity(RiskJointPlanner):
    def __init__(self, config, **kwargs):
        super().__init__(config, method="adaptive", parameter=0., **kwargs)

    def _decide_from_plans(self, state, plans, stop):
        d = super()._decide_from_plans(state, plans, stop)
        p = by_density(plans, stop, d.selected_plan, state.graph.versions)
        return replace(d, method="verification_density", cost_limit=None,
                       version_id=p.version_id, selected_plan=p,
                       expected_total=p.expected_total, expected_degradation=p.expected_degradation)
