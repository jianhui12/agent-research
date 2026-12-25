"""Experiment-only policies; legacy pilot policy names remain unchanged."""
from __future__ import annotations

import random
from dataclasses import replace

from .budget_manager import BudgetManager

from .cost_estimator import MonteCarloCostEstimator
from .joint_sampler import sample_joint_posterior
from .objective import ObjectiveConfig
from .pilot import make_policy as make_legacy_policy, POLICIES as LEGACY_POLICIES
from .policy import AMCRPolicy, PolicyDecision, feasible_candidates


EXTRA_POLICIES = (
    "terminal_once", "terminal_only", "terminal_amcr",
    "amcr_no_stop", "amcr_absolute_gain", "risk_positive_stop",
    "target_risk_impact", "amcr_independent_worlds", "amcr_optimistic_recovery",
)
BENCHMARK_POLICIES = (*LEGACY_POLICIES, *EXTRA_POLICIES)
HORIZON_POLICIES = ("exact_h1", "exact_h2", "terminal_exact_h1", "terminal_exact_h2")
EXACT_POLICIES = ("amcr_exact", "terminal_amcr_exact", *HORIZON_POLICIES)
# 新策略均显式选择，不改变默认 benchmark 和旧 exact 注册组。
DECOUPLED_SCOPES = {
    "risk_joint_verify_only": "verify_only",
    "risk_joint_recover_only": "recover_only",
    "risk_joint_within": "within_kind",
    "risk_joint_defer": "defer",
    "risk_joint_within_defer": "within_defer",
}
TIMING_POLICIES = {
    f"timing_{prefix}_{rule}": (scope, rule)
    for prefix, scope in (("rd", "defer"), ("f", "full"))
    for rule in ("value", "reserve", "both")
}
RISK_POLICIES = {
    "risk_joint_eta01": ("eta", .1),
    "risk_joint_eta025": ("eta", .25),
    "risk_joint_eta05": ("eta", .5),
    "risk_joint_eta10": ("eta", 1.),
    "risk_joint_eps025": ("epsilon", .25),
    "risk_joint_eps05": ("epsilon", .5),
    "risk_joint_adaptive": ("adaptive", .1),
    "target_priority": ("adaptive", 0.),
    "verification_density": ("adaptive", 0.),
    **{"recheck_" + rule: ("adaptive", 0.) for rule in ("blind", "reserve", "joint")},
    **{"reselect_" + rule: ("adaptive", 0.) for rule in ("pair", "all")},
    "parent_pair": ("adaptive", 0.),
    **{"guarded_" + k: ("adaptive", 0.) for k in ("pair", "dynamic", "parent")},
    **{"path_" + k: ("adaptive", 0.) for k in ("commit", "blind", "adaptive")},
    **{"boundary_" + k: ("adaptive", 0.) for k in ("tail", "single", "fixed", "near", "safe")},
    **{"order_" + k: ("adaptive", 0.) for k in ("tail", "leaf", "up", "joint", "safe")},
    **{"retry_" + k: ("adaptive", 0.)
       for k in ("stop", "local", "total", "damage", "preserve")},
    **{"cross_" + k: ("adaptive", 0.)
       for k in ("single", "narrow", "horizon", "protect", "signal")},
    "dynamic_pair": ("adaptive", 0.),
    "risk_joint_zero": ("adaptive", 0.),
    **{name: ("adaptive", .1) for name in DECOUPLED_SCOPES},
    **{name: ("adaptive", .1) for name in TIMING_POLICIES},
}
JOINT_POLICIES = (*RISK_POLICIES, "joint_r1", "joint_v1r1", "joint_v2r1",
                  "joint_fail_v2r1", "joint_v2r1_uncached", "joint_v2r2",
                  "joint_v2r1_memo", "joint_v2r1_bound", "joint_v2r1_efficient")
AVAILABLE_POLICIES = (*BENCHMARK_POLICIES, *EXACT_POLICIES, *JOINT_POLICIES)


class TerminalPolicy:
    """Risk-first restricted to required outputs; once restricts to v1.

    All benchmark episodes start from a fresh v1 graph. No oracle input.
    """
    def __init__(self, config: ObjectiveConfig, *, once: bool, seed: int,
                 posterior_samples: int):
        self.targets = frozenset(t.logical_node_id for t in config.targets)
        self.once = once
        self.seed = seed
        self.samples = posterior_samples

    def decide(self, state):
        candidates = [
            v for v in feasible_candidates(state)
            if state.graph.versions[v].node_id in self.targets
            and (not self.once or state.graph.versions[v].version_index == 1)
        ]
        if not candidates:
            return PolicyDecision(None, "no_feasible_candidate")
        posterior = sample_joint_posterior(
            state.graph, state.observations, samples=self.samples, seed=self.seed)
        best = min(candidates, key=lambda v: (-posterior.marginal(v), v))
        return PolicyDecision(best, "verify")


class RiskPositiveStop:
    """Rank by posterior risk among the SAME positive-gain set as AMCR."""
    def __init__(self, estimator):
        self.amcr = AMCRPolicy(estimator)
        self.estimator = estimator

    def decide(self, state):
        d = self.amcr.decide(state)
        if d.version_id is None:
            return d
        # Reconstruct the exact same posterior bank seed used in estimate_many.
        posterior = self.estimator._posterior(
            state, random.Random(self.estimator.seed).getrandbits(64))
        eligible = [a for a in d.ranking if a.conservative_gain > self.amcr.min_gain]
        best = min(eligible, key=lambda a: (-posterior.marginal(a.version_id), a.version_id))
        return PolicyDecision(best.version_id, "verify", d.ranking, d.comparison)


class TargetRiskImpact:
    """Loss-weighted reachable required outputs, counted once; no recovery model."""
    def __init__(self, config, *, seed, posterior_samples):
        self.config = config
        self.seed = seed
        self.samples = posterior_samples

    def decide(self, state):
        candidates = feasible_candidates(state)
        if not candidates:
            return PolicyDecision(None, "no_feasible_candidate")
        posterior = sample_joint_posterior(
            state.graph, state.observations, samples=self.samples, seed=self.seed)
        targets = {state.current_version_id(t.logical_node_id): t.error_loss
                   for t in self.config.targets}
        def score(v):
            affected = set(state.graph.get_affected_nodes(v)) | {v}
            impact = sum(w for d, w in targets.items()
                         if d in affected and state.is_usable(d))
            return posterior.marginal(v) * impact / state.graph.versions[v].verify_cost
        return PolicyDecision(min(candidates, key=lambda v: (-score(v), v)), "verify")


class _IndependentWorlds:
    """Retain exact/MC marginal beliefs, intentionally discard joint correlation."""
    def __init__(self, posterior):
        self.method = posterior.method + "_independent_marginals"
        self.effective_sample_size = posterior.effective_sample_size
        self.log_evidence_probability = posterior.log_evidence_probability
        ids = sorted(posterior.particles[0].errors)
        self.risks = {v: posterior.marginal(v) for v in ids}

    def draw(self, count, *, seed=0):
        rng = random.Random(seed)
        return tuple({v: rng.random() < p for v, p in self.risks.items()}
                     for _ in range(count))


class IndependentWorldEstimator(MonteCarloCostEstimator):
    """Ablates joint rollout sampling, NOT the correlation-aware inference step.

    Independent assignments may violate deterministic DAG relationships.
    Only the planner is changed; the actual environment remains joint.
    """
    def _posterior(self, state, seed):
        return _IndependentWorlds(super()._posterior(state, seed))


class OptimisticRecoveryEstimator(MonteCarloCostEstimator):
    """Planner-only ablation: ignore recovery limits, failures and weighted costs.

    Keep residual/replay error probabilities and dependency semantics intact.
    This intentionally optimistic planner still executes in the original
    simulator under the actual hard budgets and actual recovery parameters.
    """
    def __init__(self, config, **kwargs):
        super().__init__(replace(config, lambda_r=0), **kwargs)

    def estimate_many(self, state, candidate_version_ids):
        branch = state.fork()
        current = [branch.graph.versions[n.current_version_id]
                   for n in branch.graph.logical_nodes.values()
                   if n.current_version_id is not None]
        bound = sum(a.repair_cost + a.recompute_cost for a in current)
        branch.budgets = BudgetManager(
            state.budgets.verification_remaining,
            max(bound, state.budgets.recovery_remaining),
        )
        for a in current:
            a.repair_success_prob = 1.0
            a.recompute_success_prob = 1.0
        # This intentionally optimistic model also ignores observed past
        # operational failures. Do not condition on incompatible old draws.
        from .state import DAVState
        optimistic = DAVState(branch.graph, branch.budgets,
                              observations=branch.observations,
                              recovery_semantics=branch.recovery_semantics)
        return super().estimate_many(optimistic, candidate_version_ids)


def make_benchmark_policy(name, config, *, seed, rollouts, posterior_samples):
    kwargs = dict(seed=seed, rollouts=rollouts, posterior_samples=posterior_samples)
    if name in ("joint_v2r1_memo", "joint_v2r1_bound", "joint_v2r1_efficient"):
        from .efficient_joint_planner import EfficientJointPlanner
        return EfficientJointPlanner(config, verification_depth=2, recovery_depth=1,
                                     memoize=name != "joint_v2r1_bound",
                                     bound_pruning=name != "joint_v2r1_memo")
    if name == "target_priority":
        from .target_priority import TargetPriority
        return TargetPriority(config)
    if name == "verification_density":
        from .verification_density import VerificationDensity
        return VerificationDensity(config)
    if name == "parent_pair":
        from .parent_sources import ParentPlanner
        return ParentPlanner(config)
    if name in ("guarded_pair", "guarded_dynamic", "guarded_parent"):
        from .rollback_guard import GuardedDynamic, GuardedPair, GuardedParent
        return {"guarded_pair": GuardedPair, "guarded_dynamic": GuardedDynamic,
                "guarded_parent": GuardedParent}[name](config)
    if name in ("path_commit", "path_blind", "path_adaptive"):
        from .adaptive_paths import PathPlanner
        return PathPlanner(config, mode=name.removeprefix("path_"))
    if name.startswith("boundary_") and name in RISK_POLICIES:
        from .boundary_search import BoundaryPlanner
        return BoundaryPlanner(config, rule=name.removeprefix("boundary_"))
    if name.startswith("order_") and name in RISK_POLICIES:
        from .recovery_order import OrderPlanner
        return OrderPlanner(config, variant=name.removeprefix("order_"))
    if name.startswith("retry_") and name in RISK_POLICIES:
        from .retry_preservation import RetryPlanner
        return RetryPlanner(config, mode=name.removeprefix("retry_"))
    if name.startswith("cross_") and name in RISK_POLICIES:
        from .cross_source import CrossPlanner
        return CrossPlanner(config, rule=name.removeprefix("cross_"))
    if name == "dynamic_pair":
        from .dynamic_sources import DynamicPlanner
        return DynamicPlanner(config)
    if name in ("reselect_pair", "reselect_all"):
        from .source_reselection import SourcePlanner
        return SourcePlanner(config, mode=name.removeprefix("reselect_"))
    if name in ("recheck_blind", "recheck_reserve", "recheck_joint"):
        from .joint_recheck import RecheckPlanner
        return RecheckPlanner(config, rule=name.removeprefix("recheck_"))
    if name in TIMING_POLICIES:
        from .recovery_timing import TimingPlanner
        scope, rule = TIMING_POLICIES[name]
        return TimingPlanner(config, scope=scope, rule=rule)
    if name in RISK_POLICIES:
        from .risk_joint_planner import RiskJointPlanner
        method, parameter = RISK_POLICIES[name]
        return RiskJointPlanner(config, method=method, parameter=parameter,
                                scope=DECOUPLED_SCOPES.get(name, "full"))
    if name in JOINT_POLICIES:
        from .joint_planner import JointPlanner
        return JointPlanner(
            config,
            verification_depth=0 if name == "joint_r1" else (1 if name == "joint_v1r1" else 2),
            recovery_depth=2 if name == "joint_v2r2" else 1,
            failed_only=name == "joint_fail_v2r1",
            reuse_recovery=name != "joint_v2r1_uncached",
        )
    if name in HORIZON_POLICIES:
        from .exact_lookahead import ExactHorizonPolicy
        return ExactHorizonPolicy(
            config, horizon=1 if name.endswith("h1") else 2,
            target_ids=tuple(t.logical_node_id for t in config.targets)
                       if name.startswith("terminal_") else None,
        )
    if name in EXACT_POLICIES:
        from .exact_cost_estimator import ExactCostEstimator
        return AMCRPolicy(
            ExactCostEstimator(config),
            target_ids=tuple(t.logical_node_id for t in config.targets)
                       if name == "terminal_amcr_exact" else None,
        )
    if name in LEGACY_POLICIES:
        return make_legacy_policy(name, config, **kwargs)
    if name in ("terminal_once", "terminal_only"):
        return TerminalPolicy(config, once=name == "terminal_once",
                              seed=seed, posterior_samples=posterior_samples)
    if name == "target_risk_impact":
        return TargetRiskImpact(config, seed=seed, posterior_samples=posterior_samples)
    if name not in EXTRA_POLICIES:
        raise ValueError(f"Unknown benchmark policy: {name}")
    estimator_cls = {
        "amcr_independent_worlds": IndependentWorldEstimator,
        "amcr_optimistic_recovery": OptimisticRecoveryEstimator,
    }.get(name, MonteCarloCostEstimator)
    estimator = estimator_cls(config, **kwargs)
    if name == "risk_positive_stop":
        return RiskPositiveStop(estimator)
    return AMCRPolicy(
        estimator,
        adaptive_stop=name != "amcr_no_stop",
        normalize_cost=name != "amcr_absolute_gain",
        target_ids=tuple(t.logical_node_id for t in config.targets)
                   if name == "terminal_amcr" else None,
    )
