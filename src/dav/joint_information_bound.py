"""单恢复子问题的完美信息下界（有限枚举，不读取环境隐藏真值）。

先构造所有当前/历史版本的假设错误世界，再计算每个世界下各恢复动作
的条件期望成本。恢复操作结果与新版本的错误仍是随机变量。
"""
from __future__ import annotations

import math
import numpy as np

from .error_model import _prob
from .objective import _partition


class BoundLimitExceeded(RuntimeError):
    """仅下界的额外计算上限；调用方可放弃剪枝，继续精确搜索。"""


def _assignments(ids):
    n = len(ids)
    indices = np.arange(1 << n, dtype=np.uint64)
    return {v: ((indices >> np.uint64(i)) & np.uint64(1)).astype(bool)
            for i, v in enumerate(ids)}


def _conditional_error(graph, v, labels):
    p = _prob(graph.versions[v].intrinsic_error_prob, "intrinsic_error_prob")
    for u in sorted(graph.graph.predecessors(v)):
        transmission = _prob(graph.graph.edges[u, v]["propagation_prob"], "propagation_prob")
        p = p + (1-p)*transmission*labels[u]
    return p


class PerfectInformationBound:
    """固定结构下的免费完美信息成本包络；按证据重加权。

    输入 templates 必须覆盖所有可用且源恢复成本可负担的版本。
    仅适用于至多一次未来恢复宏动作；该动作可含多个级联操作。
    """
    def __init__(self, state, config, templates, *, max_old_variables=12,
                 max_joint_variables=16, max_cells=2_000_000):
        self.ids = tuple(sorted(state.graph.versions))
        if len(self.ids) > max_old_variables:
            raise BoundLimitExceeded("Too many old-version variables")
        self.cells = 0
        self.max_cells = max_cells
        self.max_joint_variables = max_joint_variables
        self.graph = state.graph
        self.labels = _assignments(self.ids)
        self.size = 1 << len(self.ids)
        self._charge(self.size)
        log_prior = np.zeros(self.size, dtype=float)
        for v in self.ids:
            p = _conditional_error(state.graph, v, self.labels)
            likelihood = np.where(self.labels[v], p, 1-p)
            with np.errstate(divide="ignore"):
                log_prior += np.log(likelihood)
        self.log_prior = log_prior
        usable, blocked = _partition(state, config)
        stop = np.full(self.size, math.fsum(t.blocked_loss for t in blocked), dtype=float)
        for t, v in usable:
            stop += t.error_loss*self.labels[v]
        envelope = stop.copy()
        for v in sorted(templates):
            action = np.zeros(self.size, dtype=float)
            records = templates[v]
            total_mass = math.fsum(mass for mass, _, _ in records)
            if not math.isclose(total_mass, 1., rel_tol=1e-10, abs_tol=1e-10):
                raise ArithmeticError("Invalid recovery probability mass in PI bound")
            for mass, child, outcome in records:
                action += mass*(config.lambda_r*outcome.recovery_spent
                                + self._conditional_loss(child, config))
            envelope = np.minimum(envelope, action/total_mass)
        if not np.all(np.isfinite(envelope)) or np.any(envelope < 0):
            raise ArithmeticError("Invalid perfect information envelope")
        self.envelope = envelope

    def _charge(self, cells):
        self.cells += cells
        if self.cells > self.max_cells:
            raise BoundLimitExceeded("Perfect information cell limit")

    def _conditional_loss(self, child, config):
        graph = child.graph
        if not set(self.ids).issubset(graph.versions):
            raise AssertionError("Recovery removed historical versions")
        new_ids = tuple(sorted(set(graph.versions) - set(self.ids)))
        if len(self.ids)+len(new_ids) > self.max_joint_variables:
            raise BoundLimitExceeded("Too many old/new variables in PI bound")
        columns = 1 << len(new_ids)
        self._charge(self.size*columns)
        usable, blocked = _partition(child, config)
        loss = np.full(self.size, math.fsum(t.blocked_loss for t in blocked), dtype=float)
        # 旧世界已知；未替换的可用目标其错误状态不会重新抽样。
        new_targets = []
        for t, v in usable:
            if v in self.labels:
                loss += t.error_loss*self.labels[v]
            else:
                new_targets.append((t, v))
        if not new_targets:
            return loss
        # 联合枚举所有新增版本的错误赋值。保留 shared ancestor correlation，
        # 不使用独立边际乘积近似。旧版本真值只是内部假设变量。
        labels = {v: arr[:, None] for v, arr in self.labels.items()}
        labels.update({v: arr[None, :] for v, arr in _assignments(new_ids).items()})
        weights = np.ones((self.size, columns), dtype=float)
        for v in new_ids:
            p = _conditional_error(graph, v, labels)
            weights *= np.where(labels[v], p, 1-p)
        norm = weights.sum(axis=1)
        if not np.allclose(norm, 1., atol=1e-10, rtol=1e-10):
            raise ArithmeticError("Invalid conditional new-version probability mass")
        for t, v in new_targets:
            loss += t.error_loss*(weights*labels[v]).sum(axis=1)/norm
        return loss

    def value(self, observations):
        # 所有历史观测均针对固定图的版本；verifier 条件独立。
        weights = self.log_prior.copy()
        for v, label in sorted(observations.items()):
            a = self.graph.versions[v]
            sen = _prob(a.verifier_sensitivity, "sensitivity")
            spe = _prob(a.verifier_specificity, "specificity")
            if label == "fail":
                likelihood = np.where(self.labels[v], sen, 1-spe)
            elif label == "pass":
                likelihood = np.where(self.labels[v], 1-sen, spe)
            else:
                raise ValueError("Invalid verification label")
            with np.errstate(divide="ignore"):
                weights += np.log(likelihood)
        normalizer = np.max(weights)
        if not np.isfinite(normalizer):
            raise ArithmeticError("Zero-probability evidence in PI bound")
        posterior = np.exp(weights-normalizer)
        posterior /= posterior.sum()
        return float(np.dot(posterior, self.envelope))
