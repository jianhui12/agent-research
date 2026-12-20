"""Exact two-step, observation-adaptive planning for synthetic DAV.

The action is still verify a current version and recover automatically on FAIL.
Only the horizon changes: a second action may depend on the first observed
verification and operational recovery results. No hidden error labels are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .cost_estimator import ActionEstimate
from .exact_belief import ExactLimitExceeded
from .exact_cost_estimator import ExactCostComparison, ExactCostEstimator, _expected_objective, _estimate
from .policy import AMCRPolicy, feasible_candidates
from .state import DAVState
from .transition import validate_candidate


@dataclass(frozen=True)
class ContinuationBranch:
    probability: float
    observation: str
    recovery_events: tuple[tuple[str, str, str, str | None], ...]
    verification_remaining: float
    recovery_remaining: float
    second_action: str | None
    stop_cost: float
    planned_cost: float
    transaction_status: str = "not_transactional"


@dataclass(frozen=True)
class ExactTwoStepComparison(ExactCostComparison):
    horizon: int
    one_step_expected_total: dict[str, float]
    continuation_probability: dict[str, float]
    successor_count: dict[str, int]
    second_stage_recovery_replays: dict[str, int]
    continuations: dict[str, tuple[ContinuationBranch, ...]]


class ExactTwoStepEstimator(ExactCostEstimator):
    """Bellman backup over all first-action successors, then exact H1.

    A root action may have negative one-step gain but positive two-step gain.
    STOP is available in every successor. Costs are charged relative to the
    root checkpoint, once per action. Both root and continuation use absolute
    expected cost, not gain per verification-cost density.

    target_ids restricts both stages by logical task target ID, so replacement
    versions are eligible. Without it, all feasible current versions can be
    considered at stage two, including versions not present at stage one.
    """

    def __init__(self, config, *, target_ids=None, max_factor_variables=18,
                 max_recovery_replays=4096, max_successors=4096):
        super().__init__(config, max_factor_variables=max_factor_variables,
                         max_recovery_replays=max_recovery_replays)
        if type(max_successors) is not int or max_successors < 1:
            raise ValueError("max_successors must be a positive integer")
        self.target_ids = None if target_ids is None else frozenset(target_ids)
        self.max_successors = max_successors
        self.one_step = ExactCostEstimator(
            config, max_factor_variables=max_factor_variables,
            max_recovery_replays=max_recovery_replays)

    def _candidates(self, state):
        candidates = feasible_candidates(state)
        if self.target_ids is not None:
            candidates = [v for v in candidates
                          if state.graph.versions[v].node_id in self.target_ids]
        return candidates

    @staticmethod
    def _best(comparison):
        # Same absolute-gain, strictly positive gate and ID tie-break as H1.
        eligible = [a for a in comparison.candidates.values()
                    if a.marginal_reduction > 0]
        if not eligible:
            return comparison.baseline
        return min(eligible, key=lambda a: (-a.marginal_reduction, a.version_id))

    def estimate_many(self, state: DAVState,
                      candidate_version_ids: Iterable[str]) -> ExactTwoStepComparison:
        candidates = tuple(dict.fromkeys(candidate_version_ids))
        for v in candidates:
            validate_candidate(state, v)
            if self.target_ids is not None and state.graph.versions[v].node_id not in self.target_ids:
                raise ValueError(f"Candidate outside target scope: {v}")
        root_checkpoint = state.checkpoint()
        belief = self._belief(state)
        stop = _expected_objective(state, self.config, root_checkpoint, belief)
        baseline = _estimate(None, [(1., stop, None)], stop.total)
        estimates, paths, replays = {}, {}, {}
        one_step, continuation_prob, counts, child_replays, plans = {}, {}, {}, {}, {}
        total_successors = 0

        for v in candidates:
            branches = []
            records = []
            paths[v] = replays[v] = child_replays[v] = 0
            for mass, successor, label, recovery, count in self.successors(
                    state, v, belief=belief):
                total_successors += 1
                if total_successors > self.max_successors:
                    raise ExactLimitExceeded(
                        f"Two-step search exceeded {self.max_successors} first-stage successors")
                if label == "fail":
                    paths[v] += 1
                    replays[v] = count
                # Child baseline and estimates exclude already incurred root
                # action costs. Add those costs back exactly once below.
                child = self.one_step.estimate_many(successor, self._candidates(successor))
                best = self._best(child)
                child_replays[v] += sum(child.recovery_replays.values())
                costs = successor.costs_since(root_checkpoint)
                immediate = (self.config.lambda_v * costs.verification
                             + self.config.lambda_r * costs.recovery)
                branches.append((mass, label, costs, child.baseline, best))
                events = () if recovery is None else tuple(
                    (e.action, e.version_id, e.outcome, e.new_version_id)
                    for e in recovery.events)
                budget = successor.checkpoint()
                records.append(ContinuationBranch(
                    probability=mass, observation=label, recovery_events=events,
                    verification_remaining=budget.verification_remaining,
                    recovery_remaining=budget.recovery_remaining,
                    second_action=best.version_id,
                    stop_cost=immediate + child.baseline.expected_total,
                    planned_cost=immediate + best.expected_total,
                    transaction_status=("not_transactional" if recovery is None
                                        else recovery.transaction_status)))

            mass_sum = math.fsum(b[0] for b in branches)
            if not math.isclose(mass_sum, 1., abs_tol=1e-10, rel_tol=1e-10):
                raise ArithmeticError(f"Two-step action probability mass is {mass_sum}")

            def mean(f):
                return math.fsum(p * f(label, costs, base, best)
                                 for p, label, costs, base, best in branches) / mass_sum

            ev = mean(lambda label, c, base, best: c.verification + best.expected_verification_cost)
            er = mean(lambda label, c, base, best: c.recovery + best.expected_recovery_cost)
            error = mean(lambda label, c, base, best: best.expected_error_loss)
            blocked = mean(lambda label, c, base, best: best.expected_blocked_loss)
            total = error + blocked + self.config.lambda_v * ev + self.config.lambda_r * er
            gain = baseline.expected_total - total
            if abs(gain) <= 1e-12 * max(1., abs(total), abs(baseline.expected_total)):
                gain = 0.
            one_step[v] = mean(lambda label, c, base, best: base.expected_total
                               + self.config.lambda_v * c.verification
                               + self.config.lambda_r * c.recovery)
            if total > one_step[v] + 1e-10 * max(1., abs(one_step[v])):
                raise ArithmeticError("Two-step plan is worse than its stop continuation")
            continuation_prob[v] = mean(lambda label, c, base, best: best.version_id is not None)
            counts[v] = len(branches)
            plans[v] = tuple(records)
            estimates[v] = ActionEstimate(
                version_id=v, expected_total=total, standard_error=0.,
                expected_error_loss=error, expected_blocked_loss=blocked,
                expected_verification_cost=ev, expected_recovery_cost=er,
                probability_any_blocked=mean(lambda label, c, base, best: best.probability_any_blocked),
                fail_probability=mean(lambda label, c, base, best: label == "fail"),
                marginal_reduction=gain, paired_gain_standard_error=0.)

        return ExactTwoStepComparison(
            baseline=baseline, candidates=estimates, rollouts=0,
            posterior_method="exact_variable_elimination_h2",
            posterior_effective_samples=None,
            log_evidence_probability=belief.log_evidence_probability,
            recovery_paths=paths, recovery_replays=replays,
            max_factor_variables=self.max_factor_variables, horizon=2,
            one_step_expected_total=one_step,
            continuation_probability=continuation_prob, successor_count=counts,
            second_stage_recovery_replays=child_replays, continuations=plans)


class ExactHorizonPolicy(AMCRPolicy):
    """Matched absolute-cost H1/H2 policies, replanned after every action."""

    def __init__(self, config, *, horizon=2, target_ids=None,
                 max_factor_variables=18, max_recovery_replays=4096,
                 max_successors=4096):
        if type(horizon) is not int or horizon not in (1, 2):
            raise ValueError("horizon must be 1 or 2")
        target_ids = None if target_ids is None else tuple(target_ids)
        limits = dict(max_factor_variables=max_factor_variables,
                      max_recovery_replays=max_recovery_replays)
        estimator = (ExactCostEstimator(config, **limits) if horizon == 1 else
                     ExactTwoStepEstimator(config, target_ids=target_ids,
                                           max_successors=max_successors, **limits))
        super().__init__(estimator, normalize_cost=False, target_ids=target_ids)
        self.horizon = horizon
