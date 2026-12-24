"""只在零风险基线已选择验证时改变验证对象。"""
from dataclasses import replace

from .risk_joint_planner import RiskJointPlanner, _order


def prioritize(plans, stop, original, targets):
    if original.kind != "verify" or original.version_id in targets:
        return original
    direct = min([stop, *(p for p in plans if p.kind == "recover")], key=_order)
    margin = 1e-12 * max(1., abs(direct.expected_total))
    eligible = (p for p in plans if p.kind == "verify" and p.version_id in targets
                and p.expected_total < direct.expected_total - margin)
    return min(eligible, key=_order, default=original)


class TargetPriority(RiskJointPlanner):
    def __init__(self, config, **kwargs):
        super().__init__(config, method="adaptive", parameter=0., **kwargs)

    def _decide_from_plans(self, state, plans, stop):
        d = super()._decide_from_plans(state, plans, stop)
        targets = {state.current_version_id(t.logical_node_id) for t in self.config.targets}
        p = prioritize(plans, stop, d.selected_plan, targets)
        # frontier 是原始 Q、D 前沿。新排序可以选择前沿外的验证。
        return replace(d, method="target_priority", cost_limit=None,
                       version_id=p.version_id, selected_plan=p,
                       expected_total=p.expected_total, expected_degradation=p.expected_degradation)
