"""Veto premature recovery when rollback would waste too much budget."""
from dataclasses import dataclass

from .dynamic_sources import DynamicPlanner
from .joint_actions import recovery_source_cost
from .parent_sources import ParentEvidence, ParentPlanner
from .source_reselection import SourcePlanner


@dataclass(frozen=True)
class GuardEvidence(ParentEvidence):
    downstream: int = 0
    rollback_waste: float = 0.
    waste_limit: float = 0.
    proposed: bool = False
    veto: bool = False


def rollback_waste(state, op):
    # A transaction has at most one commit path. Subtract that path's
    # probability-weighted spend, retaining the unconditional rollback spend.
    commit_spend = (0. if op.candidate is None else
                    state.budgets.recovery_remaining - op.candidate.budgets.recovery_remaining)
    waste = op.spent - op.p_commit * commit_spend
    if waste < -1e-10 * max(1., op.spent):
        raise ArithmeticError("negative rollback expenditure")
    return max(0., waste)


class RollbackGuard:
    evidence_class = GuardEvidence

    def _transaction_details(self, state, op):
        g = state.graph
        n = sum(state.current_version_id(g.versions[v].node_id)==v
                for v in g.get_affected_nodes(op.version_id))
        return dict(downstream=n, rollback_waste=rollback_waste(state, op),
                    waste_limit=recovery_source_cost(state, op.version_id))

    def _gate(self, switch, extra):
        cap = extra["waste_limit"]
        veto = (switch and extra["downstream"] >= 2 and
                extra["rollback_waste"] > cap + 1e-12*max(1., cap))
        return switch and not veto, dict(extra, proposed=switch, veto=veto)


class GuardedPair(RollbackGuard, SourcePlanner):
    pass


class GuardedDynamic(RollbackGuard, DynamicPlanner):
    pass


class GuardedParent(RollbackGuard, ParentPlanner):
    pass
