"""双深度精确联合规划，及单次剩余恢复的结构分支复用。

所有估值仅依赖可观测状态。预算是硬约束，搜索深度不是预算；
超过计算上限明确报错，不进行未声明的近似回退。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .exact_belief import ExactBelief, ExactLimitExceeded
from .exact_cost_estimator import ExactCostEstimator
from .joint_actions import JointAction, recovery_candidates, recover_successors, verify_successors
from .objective import _partition
from .policy import feasible_candidates


@dataclass(frozen=True)
class JointEstimate:
    action: JointAction
    expected_total: float


@dataclass(frozen=True)
class JointDecision:
    version_id: str | None
    reason: str
    action_kind: str
    baseline_cost: float
    expected_total: float
    ranking: tuple[JointEstimate, ...]
    verification_depth: int
    recovery_depth: int
    search_states: int
    recovery_replays: int


class JointPlanner:
    """计算 V(h,k)，默认滚动执行；固定根计划的值不等于滚动执行保证。"""

    def __init__(self, config, *, verification_depth=2, recovery_depth=1,
                 failed_only=False, reuse_recovery=True, max_factor_variables=18,
                 max_recovery_replays=4096, max_search_states=50000,
                 max_total_replays=100000):
        for name, n in (("verification_depth", verification_depth),
                        ("recovery_depth", recovery_depth)):
            if type(n) is not int or n < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name, n in (("max_factor_variables", max_factor_variables),
                        ("max_recovery_replays", max_recovery_replays),
                        ("max_search_states", max_search_states),
                        ("max_total_replays", max_total_replays)):
            if type(n) is not int or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.config = config
        self.h, self.k = verification_depth, recovery_depth
        self.failed_only = failed_only
        self.reuse_recovery = reuse_recovery
        self.max_factor_variables = max_factor_variables
        self.max_recovery_replays = max_recovery_replays
        self.max_search_states = max_search_states
        self.max_total_replays = max_total_replays

    def _belief(self, graph, observations):
        return ExactBelief(graph, observations, max_factor_variables=self.max_factor_variables)

    def _loss(self, state, belief):
        usable, blocked = _partition(state, self.config)
        return math.fsum(t.error_loss * belief.marginal(v) for t, v in usable) + math.fsum(
            t.blocked_loss for t in blocked)

    def _visit(self):
        self.states += 1
        if self.states > self.max_search_states:
            raise ExactLimitExceeded(f"Joint search exceeded {self.max_search_states} states")

    def _charge_replays(self, count):
        self.replays += count
        if self.replays > self.max_total_replays:
            raise ExactLimitExceeded(f"Joint search exceeded {self.max_total_replays} recovery replays")

    @staticmethod
    def _mean(weighted):
        mass = math.fsum(p for p, _ in weighted)
        if not math.isclose(mass, 1., rel_tol=1e-10, abs_tol=1e-10):
            raise ArithmeticError(f"Joint action probability mass is {mass}")
        return math.fsum(p * q for p, q in weighted) / mass

    @staticmethod
    def _choose(stop, estimates):
        if not estimates:
            return None, stop
        best = min(estimates, key=lambda e: (e.expected_total, e.action.kind,
                                             e.action.version_id))
        tol = 1e-12 * max(1., abs(stop), abs(best.expected_total))
        return (best.action, best.expected_total) if best.expected_total < stop-tol else (None, stop)

    def _branches(self, state, v):
        records = []
        last_count = 0
        for mass, child, outcome, count in recover_successors(
                state, v, max_recovery_replays=self.max_recovery_replays):
            self._charge_replays(count-last_count)
            last_count = count
            records.append((mass, child, outcome))
        return records

    def _terminal_recovery(self, state, v, templates, stop):
        # k=1 时，任何恢复后的验证都无法再改变输出，只会增加非负成本。
        # Verify 不改变图、恢复预算、已观察操作结果，因此同一 verify-only
        # 子树内的恢复分支结构和操作概率相同。只重新条件化错误分布。
        if v not in templates or not self.reuse_recovery:
            records = self._branches(state, v)
            if self.reuse_recovery:
                templates[v] = records
        else:
            records = templates[v]
        weighted = []
        for mass, child, outcome in records:
            self._visit()
            # Rollback restores the complete graph and old evidence. With
            # k=1 remaining, there is no later recovery that could exploit
            # the newly observed operation results. Its terminal loss equals
            # STOP exactly; only spent budget differs.
            if outcome.transaction_status == "rolled_back":
                loss = stop
            else:
                belief = self._belief(child.graph, state.observations)
                loss = self._loss(child, belief)
            cost = self.config.lambda_r * outcome.recovery_spent
            weighted.append((mass, cost + loss))
        return self._mean(weighted)

    def _solve(self, state, h, k, templates=None):
        self._visit()
        belief = self._belief(state.graph, state.observations)
        stop = self._loss(state, belief)
        if k == 0:
            # 无恢复能力时，纯信息不能降低期望终端损失（全期望公式）。
            return stop, (), None, stop
        if templates is None:
            templates = {}
        estimates = []
        for v in recovery_candidates(state, failed_only=self.failed_only):
            if k == 1:
                value = self._terminal_recovery(state, v, templates, stop)
            else:
                weighted = []
                for mass, child, outcome in self._branches(state, v):
                    # 图或操作证据变化，严禁复用父图的模板。
                    _, _, _, continuation = self._solve(child, h, k-1)
                    weighted.append((mass, self.config.lambda_r*outcome.recovery_spent
                                     + continuation))
                value = self._mean(weighted)
            estimates.append(JointEstimate(JointAction("recover", v), value))
        if h > 0:
            for v in feasible_candidates(state):
                weighted = []
                for mass, child, _ in verify_successors(state, v, belief):
                    _, _, _, continuation = self._solve(child, h-1, k, templates)
                    weighted.append((mass, continuation))
                cost = self.config.lambda_v * state.graph.versions[v].verify_cost
                value = cost + self._mean(weighted)
                estimates.append(JointEstimate(JointAction("verify", v), value))
        action, value = self._choose(stop, estimates)
        ranking = tuple(sorted(estimates, key=lambda e: (e.expected_total, e.action)))
        return stop, ranking, action, value

    def decide(self, state):
        self.states = self.replays = 0
        stop, ranking, action, value = self._solve(state, self.h, self.k)
        return JointDecision(
            None if action is None else action.version_id,
            ("no_positive_gain" if ranking else "no_feasible_candidate") if action is None else action.kind,
            "stop" if action is None else action.kind, stop, value, ranking,
            self.h, self.k, self.states, self.replays)


def forced_exact_value(state, config, *, verification_depth, max_states=50000):
    """小图参考：强制恢复策略的固定深度最优值，不是新的生产 baseline。"""
    if type(verification_depth) is not int or verification_depth < 0:
        raise ValueError("Invalid verification depth")
    estimator = ExactCostEstimator(config)
    visited = 0

    def solve(s, h):
        nonlocal visited
        visited += 1
        if visited > max_states:
            raise ExactLimitExceeded("Forced reference state limit")
        belief = estimator._belief(s)
        usable, blocked = _partition(s, config)
        stop = math.fsum(t.error_loss*belief.marginal(v) for t, v in usable) + math.fsum(
            t.blocked_loss for t in blocked)
        if not h:
            return stop
        values = [stop]
        checkpoint = s.checkpoint()
        for v in feasible_candidates(s):
            weighted = []
            for mass, child, _, _, _ in estimator.successors(s, v, belief=belief):
                costs = child.costs_since(checkpoint)
                weighted.append((mass, config.lambda_v*costs.verification
                                 + config.lambda_r*costs.recovery + solve(child, h-1)))
            values.append(JointPlanner._mean(weighted))
        return min(values)

    return solve(state, verification_depth)
