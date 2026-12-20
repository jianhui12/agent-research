"""Exact one-step AMCR action values for the current synthetic transition.

Integrate verification observations, enumerate reachable operational recovery
outcomes, and integrate latent error labels by exact Bayesian inference.
The original fail-on-FAIL recovery rule, budgets and AMCR ranking are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .cost_estimator import ActionEstimate, CostComparison
from .exact_belief import ExactBelief, ExactLimitExceeded
from .error_model import _prob
from .objective import ObjectiveConfig, ObjectiveResult, _partition, _result
from .recovery_engine import RecoveryEngine
from .state import DAVState
from .transition import validate_candidate


@dataclass(frozen=True)
class ExactCostComparison(CostComparison):
    recovery_paths: dict[str, int]
    recovery_replays: dict[str, int]
    max_factor_variables: int


class _RecoveryPrefix:
    """Replay one prefix of independent Bernoulli operational outcomes.

    For unassigned stochastic events, record the first branching probability
    and return a legal success draw. No branching exception is raised inside
    the engine, which deliberately catches callback exceptions.
    """
    def __init__(self, state, prefix):
        self.state = state
        self.prefix = prefix
        self.known = state.recovery_results
        self.used = 0
        self.next_probability = None

    def __call__(self, action, version_id):
        old = self.state.graph.versions[version_id]
        p = (old.repair_success_prob if action == "repair"
             else old.recompute_success_prob)
        key = (action, version_id)
        if key in self.known:
            success = self.known[key]
            if (success and p == 0) or (not success and p == 1):
                raise ValueError("Observed operation inconsistent with probability")
        elif p == 0:
            success = False
        elif p == 1:
            success = True
        elif self.used < len(self.prefix):
            success = self.prefix[self.used]
            self.used += 1
        else:
            if self.next_probability is None:
                self.next_probability = p
            success = True
        return 0.0 if success else math.nextafter(1.0, 0.0)


def _recovery_paths(failed_state, version_id, limit):
    """Yield (branch probability, isolated state, outcome, replay count).

    Branch only on actually attempted non-deterministic operations. Budget
    exhaustion and blocked-input decisions are deterministic engine outcomes,
    not independent random events. Each call starts from the same FAIL state.
    """
    stack = [((), 1.0)]
    replays = 0
    while stack:
        prefix, mass = stack.pop()
        replays += 1
        if replays > limit:
            raise ExactLimitExceeded(
                f"Recovery enumeration for {version_id} exceeded {limit} engine replays")
        branch = failed_state.fork()
        noise = _RecoveryPrefix(failed_state, prefix)
        outcome = RecoveryEngine(branch.graph, branch.budgets,
                                 recovery_semantics=branch.recovery_semantics,
                                 success_uniform=noise).recover(
            version_id, repair=lambda old: None,
            recompute=lambda node, parents: None)
        if noise.used != len(prefix) or any(e.reason for e in outcome.events):
            raise RuntimeError("Unexpected recovery replay or callback failure")
        p = noise.next_probability
        if p is None:
            branch.record_recovery(outcome)
            yield mass, branch, outcome, replays
        else:
            # Push both branches; deterministic DFS order.
            stack.append((prefix + (False,), mass * (1 - p)))
            stack.append((prefix + (True,), mass * p))


def _expected_objective(state, config, checkpoint, belief):
    usable, blocked = _partition(state, config)
    error = math.fsum(t.error_loss * belief.marginal(v) for t, v in usable)
    return _result(state, config, error, blocked, checkpoint)


def _estimate(version_id, weighted, baseline_total):
    # weighted: (mass, objective, observation); SE=0 denotes no MC sampling,
    # NOT zero variance of the realized task loss.
    mass = math.fsum(w for w, _, _ in weighted)
    if not math.isclose(mass, 1., abs_tol=1e-10, rel_tol=1e-10):
        raise ArithmeticError(f"Exact action probability mass is {mass}")
    def mean(f):
        return math.fsum(w * f(o, label) for w, o, label in weighted) / mass
    total = mean(lambda o, label: o.total)
    gain = baseline_total - total
    # Suppress floating-point residuals around mathematical zero.
    if abs(gain) <= 1e-12 * max(1., abs(total), abs(baseline_total)):
        gain = 0.
    return ActionEstimate(
        version_id, total, 0.,
        mean(lambda o, label: o.error_loss),
        mean(lambda o, label: o.blocked_loss),
        mean(lambda o, label: o.verification_cost),
        mean(lambda o, label: o.recovery_cost),
        mean(lambda o, label: bool(o.blocked_targets)),
        mean(lambda o, label: label == "fail"),
        gain, 0.,
    )


class ExactCostEstimator:
    """Deterministic reference for one-step verify / recover-on-FAIL / stop.

    Operational outcome probabilities are independent of latent correctness
    given the observable state, operation and verification label, as in
    RecoveryEngine. New artifact errors follow their recorded noisy-OR
    lineage. Thus each recovery branch can be evaluated by conditioning on
    the same historical observations plus the new FAIL, without drawing
    worlds or enumerating new intrinsic/edge primitives individually.

    Limits fail explicitly; no approximate fallback. Only synthetic
    placeholder callbacks are supported, exactly as in MonteCarloCostEstimator.
    """
    def __init__(self, config: ObjectiveConfig, *, max_factor_variables=18,
                 max_recovery_replays=4096):
        for name, n in (("max_factor_variables", max_factor_variables),
                        ("max_recovery_replays", max_recovery_replays)):
            if type(n) is not int or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.config = config
        self.max_factor_variables = max_factor_variables
        self.max_recovery_replays = max_recovery_replays

    def _belief(self, state):
        return ExactBelief(state.graph, state.observations,
                           max_factor_variables=self.max_factor_variables)

    def successors(self, state, version_id, *, belief=None):
        """Yield (probability, successor, label, recovery outcome, replay count).

        State contains all observable evidence, including previous attempted
        operation results. No latent truth is accessed. Pass has replay count 0.
        """
        validate_candidate(state, version_id)
        if belief is None:
            belief = self._belief(state)
        a = state.graph.versions[version_id]
        sen = _prob(a.verifier_sensitivity, f"{version_id}.sensitivity")
        spe = _prob(a.verifier_specificity, f"{version_id}.specificity")
        p_correct, p_error = belief.binary_probabilities(version_id)
        p_fail = p_error * sen + p_correct * (1 - spe)
        p_pass = p_error * (1 - sen) + p_correct * spe
        if p_pass > 0:
            branch = state.fork()
            branch.record_verification(version_id, "pass")
            yield p_pass, branch, "pass", None, 0
        if p_fail > 0:
            failed = state.fork()
            failed.record_verification(version_id, "fail")
            for mass, branch, outcome, count in _recovery_paths(
                    failed, version_id, self.max_recovery_replays):
                yield p_fail * mass, branch, "fail", outcome, count

    def estimate_many(self, state: DAVState,
                      candidate_version_ids: Iterable[str]) -> ExactCostComparison:
        candidates = tuple(dict.fromkeys(candidate_version_ids))
        for v in candidates:
            validate_candidate(state, v)
        checkpoint = state.checkpoint()
        belief = self._belief(state)
        log_evidence = belief.log_evidence_probability
        stop = _expected_objective(state, self.config, checkpoint, belief)
        baseline = _estimate(None, [(1., stop, None)], stop.total)
        estimates, paths, replays = {}, {}, {}
        for v in candidates:
            weighted = []
            paths[v] = replays[v] = 0
            for mass, branch, label, _, count in self.successors(state, v, belief=belief):
                if label == "fail":
                    paths[v] += 1
                    replays[v] = count
                objective = _expected_objective(
                    branch, self.config, checkpoint, self._belief(branch))
                weighted.append((mass, objective, label))
            estimates[v] = _estimate(v, weighted, stop.total)
        return ExactCostComparison(
            baseline=baseline, candidates=estimates, rollouts=0,
            posterior_method="exact_variable_elimination",
            posterior_effective_samples=None,
            log_evidence_probability=log_evidence,
            recovery_paths=paths, recovery_replays=replays,
            max_factor_variables=self.max_factor_variables,
        )

    def estimate(self, state, candidate_node=None):
        comparison = self.estimate_many(
            state, () if candidate_node is None else (candidate_node,))
        return (comparison.baseline.expected_total if candidate_node is None
                else comparison.candidates[candidate_node].expected_total)
