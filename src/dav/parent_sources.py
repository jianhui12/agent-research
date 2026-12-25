"""Optional one-edge screening correction. No additional recovery tree."""
from dataclasses import dataclass

from .dynamic_sources import DynamicPlanner, DynamicEvidence
from .joint_actions import recovery_candidates, recovery_source_cost


@dataclass(frozen=True)
class ParentEvidence(DynamicEvidence):
    parent: str | None = None
    parent_margin: float = 0.


def fail_shift(p, q, k, sensitivity, specificity):
    """Marginal approximation for the increase in parent error after FAIL."""
    j = sensitivity + specificity - 1.
    fail = 1. - specificity + j*q
    if j <= 0 or fail <= 1e-12 or 1.-p*k <= 1e-12:
        return 0.
    return j*k*p*(1.-p)*(1.-q) / ((1.-p*k)*fail)


class ParentPlanner(DynamicPlanner):
    evidence_class = ParentEvidence

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.rule = "parent"

    def _pool(self, state, child, direct, plans, checks, belief):
        sources, meta = super()._pool(state, child, direct, plans, checks, belief)
        u = meta.get("screened")
        if u is None:
            return sources, meta
        g = child.graph
        a = g.versions[u]
        if a.metadata.get("repair_mode") != "replay":
            return sources, meta
        loss = next(t.error_loss for t in self.config.targets if t.logical_node_id==a.node_id)
        viable = set(recovery_candidates(child))
        options = []
        for v in sorted(g.graph.predecessors(u)):
            if v in sources or v in state.graph.versions or v not in viable:
                continue
            descendants = [w for w in g.get_affected_nodes(v)
                           if child.current_version_id(g.versions[w].node_id)==w]
            cost = recovery_source_cost(child, v) + sum(g.versions[w].recompute_cost
                                                       for w in descendants)
            if cost > child.budgets.recovery_remaining:
                continue
            k = g.graph.edges[v, u]["propagation_prob"]
            shift = fail_shift(belief.marginal(v), belief.marginal(u), k,
                               a.verifier_sensitivity, a.verifier_specificity)
            extra = max(0., cost-recovery_source_cost(child, u))
            margin = loss*k*shift - self.config.lambda_r*extra
            if margin > 1e-12:
                options.append((-round(margin, 12), v, margin))
        if not options:
            return sources, meta
        _, parent, margin = min(options)
        return tuple(parent if v==u else v for v in sources), dict(
            meta, parent=parent, parent_margin=margin)
