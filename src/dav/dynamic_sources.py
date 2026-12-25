"""Screen a single additional recovery source without seeing the outcome."""
from dataclasses import dataclass

from .joint_actions import recovery_candidates
from .source_reselection import SourceEvidence, SourcePlanner, shortlist


@dataclass(frozen=True)
class DynamicEvidence(SourceEvidence):
    screened: str | None = None
    update_score: float = 0.


def update_score(p, sensitivity, specificity, loss):
    """Loss-weighted E[(posterior - p)+] for a binary verifier."""
    return loss * p * (1. - p) * abs(sensitivity + specificity - 1.)


class DynamicPlanner(SourcePlanner):
    evidence_class = DynamicEvidence

    def __init__(self, config, **kwargs):
        super().__init__(config, mode="pair", **kwargs)
        self.rule = "dynamic"

    def _pool(self, state, child, direct, plans, checks, belief):
        viable = set(recovery_candidates(child))
        retry = child.current_version_id(state.graph.versions[direct.version_id].node_id)
        weights = {t.logical_node_id: t.error_loss for t in self.config.targets}
        options = []
        for v in checks:
            if v == retry or v not in viable:
                continue
            a = child.graph.versions[v]
            score = update_score(belief.marginal(v), a.verifier_sensitivity,
                                 a.verifier_specificity, weights[a.node_id])
            if score > 1e-12:
                options.append((-round(score, 12), a.verify_cost, v, score))
        if not options:
            return shortlist(state, child, direct, plans, "pair"), {}
        _, _, v, score = min(options)
        sources = (retry, v) if retry in viable else (v,)
        return sources, dict(screened=v, update_score=score)
