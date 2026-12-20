"""Joint-DAV 独立动作与可观测状态转移；不改变旧版强制恢复接口。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .error_model import _prob
from .exact_cost_estimator import _recovery_paths
from .latent_state import advance_after_recovery, simulate_verification
from .policy import feasible_candidates
from .recovery_engine import RecoveryEngine
from .transition import VerificationTransition, validate_candidate


@dataclass(frozen=True, order=True)
class JointAction:
    kind: str
    version_id: str

    def __post_init__(self):
        if self.kind not in ("verify", "recover") or not self.version_id:
            raise ValueError("Invalid joint action")


def recovery_source_cost(state, version_id):
    artifact = state.graph.versions[version_id]
    replay = (artifact.metadata.get("repair_mode") == "replay"
              and state.graph.graph.in_degree(version_id) > 0)
    cost = artifact.recompute_cost if replay else artifact.repair_cost
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("Invalid recovery cost")
    return cost


def recovery_candidates(state, *, failed_only=False):
    observed = state.observations
    return sorted(v for node in state.graph.logical_nodes.values()
                  if (v := node.current_version_id) is not None
                  and state.is_usable(v)
                  and (not failed_only or observed.get(v) == "fail")
                  and recovery_source_cost(state, v) <= state.budgets.recovery_remaining)


def validate_recovery(state, version_id):
    if not state.is_usable(version_id):
        raise ValueError("Recovery requires a usable current version")
    if recovery_source_cost(state, version_id) > state.budgets.recovery_remaining:
        raise ValueError("Insufficient source recovery budget")


def verify_successors(state, version_id, belief):
    """只获取证据；保留版本、依赖关系及恢复预算。"""
    validate_candidate(state, version_id)
    a = state.graph.versions[version_id]
    pc, pe = belief.binary_probabilities(version_id)
    sen = _prob(a.verifier_sensitivity, "sensitivity")
    spe = _prob(a.verifier_specificity, "specificity")
    for probability, label in ((pc*spe + pe*(1-sen), "pass"),
                               (pe*sen + pc*(1-spe), "fail")):
        if probability > 0:
            child = state.fork()
            child.record_verification(version_id, label)
            yield probability, child, label


def recover_successors(state, version_id, *, max_recovery_replays=4096):
    """恢复不需要直接 Fail 证据；沿用原版精确恢复路径枚举。"""
    validate_recovery(state, version_id)
    yield from _recovery_paths(state, version_id, max_recovery_replays)


def execute_joint_action(state, action, truth, noise):
    """真实模拟转移；隐藏错误仅用于生成观测，不传给规划器。"""
    if set(truth) != set(state.graph.versions) or any(type(v) is not bool for v in truth.values()):
        raise ValueError("Latent truth must cover existing versions")
    v = action.version_id
    if action.kind == "verify":
        validate_candidate(state, v)
        label = simulate_verification(state.graph, v, truth, noise)
        state.record_verification(v, label)
        return VerificationTransition(v, label, None, dict(truth))
    validate_recovery(state, v)
    outcome = RecoveryEngine(
        state.graph, state.budgets,
        recovery_semantics=state.recovery_semantics,
        success_uniform=lambda a, old: state.recovery_uniform(a, old, noise.recovery_uniform),
    ).recover(v, repair=lambda old: None, recompute=lambda node, parents: None)
    state.record_recovery(outcome)
    updated = advance_after_recovery(state.graph, truth, outcome, noise)
    # 非 verifier 观测；旧版统计不得将它计入 TP/FP/TN/FN。
    return VerificationTransition(v, "recover", outcome, updated)
