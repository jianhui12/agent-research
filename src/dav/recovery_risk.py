"""Observable one-recovery risk under DAV's atomic transaction model."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .joint_actions import recover_successors
from .joint_loss_distribution import JointLossDistribution, LossPair, joint_loss_distribution
from .objective import ObjectiveConfig
from .state import DAVState


@dataclass(frozen=True)
class RecoveryRisk:
    version_id: str
    distribution: JointLossDistribution
    p_commit: float
    expected_recovery_cost: float
    expected_total: float
    replays: int

    @property
    def p_harm_given_commit(self):
        if self.p_commit == 0:
            return None
        return self.distribution.p_harm / self.p_commit

    @property
    def expected_gain(self):
        return self.distribution.expected_old - self.expected_total


def estimate_recovery_risk(state: DAVState, version_id: str, config: ObjectiveConfig,
                           *, max_factor_variables=18, max_recovery_replays=4096
                           ) -> RecoveryRisk:
    """Predict before execution; costs exclude prior spending and later actions.

    Operational events depend on recorded outcomes, not hidden semantic labels.
    Every rollback is an identity coupling of the old target vector. All
    successful paths use the same DAG in the synthetic transactional engine.
    """
    template = _operation_template(state, version_id, max_recovery_replays)
    return _conditional_risk(state, template, config, max_factor_variables)


@dataclass(frozen=True)
class _OperationTemplate:
    version_id: str
    candidate: DAVState | None
    p_commit: float
    p_rollback: float
    spent: float
    replays: int
    rollback_balances: tuple[tuple[float, float], ...] = ()


def _operation_template(state, version_id, max_recovery_replays):
    """Reusable only within one decision's verification-only subtree."""
    if state.recovery_semantics != "transactional":
        raise ValueError("Expected transactional recovery")
    if type(max_recovery_replays) is not int or max_recovery_replays < 1:
        raise ValueError("max_recovery_replays must be a positive integer")
    commits, rollbacks, costs = [], [], []
    balances = []
    candidate = None
    for mass, child, outcome, count in recover_successors(
            state, version_id, max_recovery_replays=max_recovery_replays):
        costs.append(mass * outcome.recovery_spent)
        if outcome.transaction_status == "committed":
            if candidate is not None:
                raise ArithmeticError("Expected a single all-success path")
            candidate = child
            commits.append(mass)
        elif outcome.transaction_status == "rolled_back":
            rollbacks.append(mass)
            balances.append((mass,child.budgets.recovery_remaining))
        else:
            raise ValueError("Unexpected recovery status")
    pc, pr = math.fsum(commits), math.fsum(rollbacks)
    total = pc + pr
    if not math.isclose(total, 1., rel_tol=1e-10, abs_tol=1e-10):
        raise ArithmeticError("Invalid recovery probability mass")
    pc, pr = pc / total, pr / total
    spent = math.fsum(costs) / total
    return _OperationTemplate(version_id, candidate, pc, pr, spent, count,
                              tuple((p/total,r) for p,r in balances))


def _conditional_risk(state, template, config, max_factor_variables):
    """Recondition the success graph on this branch's verification evidence."""
    candidate = template.candidate
    if candidate is not None and candidate.observations != state.observations:
        # Read-only view for inference. Never execute actions from this view.
        candidate = DAVState(candidate.graph, candidate.budgets, observations=state.observations,
                             recovery_semantics="transactional")
    success = joint_loss_distribution(state, candidate if candidate is not None else state,
                                      config, max_factor_variables=max_factor_variables)
    return _mix_risk(template, config, success)


def _mix_risk(template, config, success):
    """Same transactional mixture for fresh or cached loss layouts."""
    pc, pr, spent = template.p_commit, template.p_rollback, template.spent
    masses = {}
    for pair in success.pairs:
        for key, weight in (((pair.old, pair.new), pc), ((pair.old, pair.old), pr)):
            if weight:
                masses[key] = masses.get(key, 0.) + weight * pair.probability
    dist = JointLossDistribution(tuple(LossPair(a, b, p) for (a, b), p in sorted(masses.items())))
    return RecoveryRisk(template.version_id, dist, pc, spent,
                        dist.expected_new + config.lambda_r * spent, template.replays)
