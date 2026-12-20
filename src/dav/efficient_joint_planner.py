"""高效 Joint-DAV：固定结构证据状态合并、完美信息界与条件计划。

保留 v0.6 JointPlanner 作为不变的精确参照。只剪内部验证动作，
根动作排名仍是完整精确 Q 值，不把下界误当成动作价值。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .joint_actions import JointAction, recovery_candidates, verify_successors
from .joint_information_bound import BoundLimitExceeded, PerfectInformationBound
from .joint_planner import JointDecision, JointEstimate, JointPlanner
from .policy import feasible_candidates


@dataclass(frozen=True)
class JointContinuation:
    probability: float
    observation: str
    recovery_events: tuple[tuple[str, str, str, str | None], ...]
    verification_remaining: float
    recovery_remaining: float
    immediate_cost: float
    next_action_kind: str
    next_version_id: str | None
    successor_stop_cost: float
    continuation_cost: float
    transaction_status: str = "not_transactional"


@dataclass(frozen=True)
class EfficientJointDecision(JointDecision):
    memo_hits: int
    memo_entries: int
    bound_evaluations: int
    bound_skips: int
    pi_cells: int
    pruned_verifications: int
    continuations: tuple[JointContinuation, ...]


class _Scope:
    """仅在没有恢复转移的子树内共享；不通过不完整图哈希跨结构合并。"""
    def __init__(self):
        self.templates = {}
        self.memo = {}
        self.pi = None
        self.pi_unavailable = False


class EfficientJointPlanner(JointPlanner):
    def __init__(self, config, *, memoize=True, bound_pruning=True,
                 max_memo_entries=50000, max_pi_old_variables=12,
                 max_pi_joint_variables=16, max_pi_cells=2_000_000, **kwargs):
        super().__init__(config, **kwargs)
        for name, n in (("max_memo_entries", max_memo_entries),
                        ("max_pi_old_variables", max_pi_old_variables),
                        ("max_pi_joint_variables", max_pi_joint_variables),
                        ("max_pi_cells", max_pi_cells)):
            if type(n) is not int or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        if max_pi_old_variables > 20 or max_pi_joint_variables > 20:
            raise ValueError("PI enumeration variable limit cannot exceed 20")
        if bound_pruning and (not self.reuse_recovery or self.failed_only):
            raise ValueError("PI pruning requires unrestricted recovery and template reuse")
        self.memoize = memoize
        self.bound_pruning = bound_pruning
        self.max_memo_entries = max_memo_entries
        self.max_pi_old_variables = max_pi_old_variables
        self.max_pi_joint_variables = max_pi_joint_variables
        self.max_pi_cells = max_pi_cells

    @staticmethod
    def _key(state, h, k):
        # G / M / Br 在 scope 内固定；h,k,Bv,O 共同决定剩余最优值。
        # 不四舍五入预算，避免浮点预算边界上将不同可行集误合并。
        return (h, k, state.budgets.verification_remaining,
                tuple(sorted(state.observations.items())))

    @staticmethod
    def _continuation(mass, label, state, immediate, stop, action, value,
                      outcome=None, recovery_remaining=None):
        events = () if outcome is None else tuple(
            (e.action, e.version_id, e.outcome, e.new_version_id) for e in outcome.events)
        return JointContinuation(
            mass, label, events, state.budgets.verification_remaining,
            state.budgets.recovery_remaining if recovery_remaining is None else recovery_remaining,
            immediate, "stop" if action is None else action.kind,
            None if action is None else action.version_id, stop, value,
            "not_transactional" if outcome is None else outcome.transaction_status)

    def _records(self, state, v, scope):
        if self.reuse_recovery and v in scope.templates:
            return scope.templates[v]
        records = self._branches(state, v)
        if self.reuse_recovery:
            scope.templates[v] = records
        return records

    def _terminal_value(self, state, v, scope, stop, *, record_plan):
        weighted, plans = [], []
        for mass, child, outcome in self._records(state, v, scope):
            self._visit()
            # A rolled-back branch has identical terminal error/blocked loss.
            # Do not repeat variable elimination for identical old evidence.
            if outcome.transaction_status == "rolled_back":
                loss = stop
            else:
                belief = self._belief(child.graph, state.observations)
                loss = self._loss(child, belief)
            immediate = self.config.lambda_r*outcome.recovery_spent
            weighted.append((mass, immediate+loss))
            if record_plan:
                # 模板中的验证预算可能来自较早的证据状态，实际 Verify
                # 不会改变恢复预算，而 Recover 不消耗验证预算。
                plans.append(self._continuation(
                    mass, "recover", state, immediate, loss, None, loss,
                    outcome, recovery_remaining=child.budgets.recovery_remaining))
        return self._mean(weighted), tuple(plans)

    def _pi_value(self, state, scope, candidates):
        if scope.pi_unavailable:
            return None
        if scope.pi is None:
            if set(scope.templates) != set(candidates):
                raise AssertionError("PI bound requires the complete recovery action set")
            try:
                scope.pi = PerfectInformationBound(
                    state, self.config, scope.templates,
                    max_old_variables=self.max_pi_old_variables,
                    max_joint_variables=self.max_pi_joint_variables,
                    max_cells=self.max_pi_cells)
            except BoundLimitExceeded:
                # 只关闭该 scope 的剪枝，搜索仍然精确。不是 MC fallback。
                scope.pi_unavailable = True
                self.bound_skips += 1
                return None
            self.pi_cells += scope.pi.cells
        self.bound_evaluations += 1
        return scope.pi.value(state.observations)

    def _solve_efficient(self, state, h, k, scope=None, *, root=False):
        if scope is None:
            scope = _Scope()
        key = self._key(state, h, k)
        if not root and self.memoize and key in scope.memo:
            self.memo_hits += 1
            stop, action, value = scope.memo[key]
            return stop, (), action, value
        self._visit()
        belief = self._belief(state.graph, state.observations)
        stop = self._loss(state, belief)
        estimates = []
        plans_by_action = {}
        if k > 0:
            candidates = recovery_candidates(state, failed_only=self.failed_only)
            for v in candidates:
                action = JointAction("recover", v)
                if k == 1:
                    value, plans = self._terminal_value(state, v, scope, stop, record_plan=root)
                else:
                    weighted, records = [], []
                    # 恢复后 graph/Br/M 可能变化，必须创建新 scope。
                    for mass, child, outcome in self._branches(state, v):
                        child_stop, _, next_action, continuation = self._solve_efficient(child, h, k-1)
                        immediate = self.config.lambda_r*outcome.recovery_spent
                        weighted.append((mass, immediate+continuation))
                        if root:
                            records.append(self._continuation(
                                mass, "recover", child, immediate, child_stop,
                                next_action, continuation, outcome))
                    value, plans = self._mean(weighted), tuple(records)
                estimates.append(JointEstimate(action, value))
                if root:
                    plans_by_action[action] = plans
            if h > 0:
                verifies = feasible_candidates(state)
                incumbent = min([stop] + [e.expected_total for e in estimates])
                pi = None
                # 根排名必须是完整精确值。仅内部子问题可以剪动作。
                if self.bound_pruning and not root and k == 1 and verifies:
                    pi = self._pi_value(state, scope, candidates)
                    if pi is not None:
                        tolerance = 1e-9*max(1., abs(pi), abs(incumbent))
                        if pi > incumbent+tolerance:
                            raise ArithmeticError("PI bound exceeds feasible upper bound")
                for v in verifies:
                    cost = self.config.lambda_v*state.graph.versions[v].verify_cost
                    # 先付当前验证成本；即使随后免费获得全部旧版本真值，
                    # 也不能优于 PI。保留相等和数值临界动作，避免改变 tie。
                    if pi is not None:
                        lower = cost+pi
                        guard = 1e-9*max(1., abs(lower), abs(incumbent))
                        if lower > incumbent+guard:
                            self.pruned_verifications += 1
                            continue
                    weighted, records = [], []
                    for mass, child, label in verify_successors(state, v, belief):
                        child_stop, _, next_action, continuation = self._solve_efficient(child, h-1, k, scope)
                        weighted.append((mass, continuation))
                        if root:
                            records.append(self._continuation(
                                mass, label, child, cost, child_stop, next_action, continuation))
                    value = cost+self._mean(weighted)
                    action = JointAction("verify", v)
                    estimates.append(JointEstimate(action, value))
                    if root:
                        plans_by_action[action] = tuple(records)
                    incumbent = min(incumbent, value)
        action, value = self._choose(stop, estimates)
        if self.memoize and not root and self.memo_entries < self.max_memo_entries:
            scope.memo[key] = (stop, action, value)
            self.memo_entries += 1
        ranking = tuple(sorted(estimates, key=lambda e: (e.expected_total, e.action))) if root else ()
        if root:
            self.continuations = () if action is None else plans_by_action[action]
        return stop, ranking, action, value

    def decide(self, state):
        self.states = self.replays = 0
        self.memo_hits = self.memo_entries = self.bound_evaluations = 0
        self.bound_skips = self.pi_cells = self.pruned_verifications = 0
        self.continuations = ()
        stop, ranking, action, value = self._solve_efficient(state, self.h, self.k, root=True)
        return EfficientJointDecision(
            None if action is None else action.version_id,
            ("no_positive_gain" if ranking else "no_feasible_candidate") if action is None else action.kind,
            "stop" if action is None else action.kind,
            stop, value, ranking, self.h, self.k, self.states, self.replays,
            self.memo_hits, self.memo_entries, self.bound_evaluations,
            self.bound_skips, self.pi_cells, self.pruned_verifications, self.continuations)
