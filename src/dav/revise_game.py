"""三个整局场景对有限策略树。仅对根部权重做对抗，风险按每个执行历史约束。"""
from dataclasses import dataclass
from itertools import combinations

from .revise_graph import Graph, EQUAL, dot
from .revise_model import BUDGETS


def _solve(rows):
    """小型线性方程组。近奇异候选跳过，最终用原始上下界核对间隙。"""
    a = [list(x) for x in rows]
    for j in range(len(a)):
        k = max(range(j, len(a)), key=lambda i: abs(a[i][j]))
        if abs(a[k][j]) < 1e-13:
            return None
        a[j], a[k] = a[k], a[j]
        a[j] = [x/a[j][j] for x in a[j]]
        for i in range(len(a)):
            if i != j:
                a[i] = [x-a[i][j]*y for x, y in zip(a[i], a[j])]
    values = [r[-1] for r in a[:-1]]
    if min(values) < -1e-9:
        return None
    values = [max(0., v) for v in values]
    return tuple(x/sum(values) for x in values)


def restricted(rows):
    """原问题的支持至多三棵策略。对偶用三维单纯形上的上包络求解。"""
    if not rows or not all(len(r) == 3 for r in rows):
        raise ValueError("expected three scenarios and at least one policy")
    lower, support = -1., None
    for n in range(1, min(len(rows), 3)+1):
        for ids in combinations(range(len(rows)), n):
            for active in combinations(range(3), n):
                eq = [[1.]*n + [0., 1.]]
                eq += [[rows[i][j] for i in ids]+[-1., 0.] for j in active]
                x = _solve(eq)
                if x is None:
                    continue
                v = min(sum(w*rows[i][j] for i, w in zip(ids, x)) for j in range(3))
                if v > lower:
                    lower, support = v, [(i, w) for i, w in zip(ids, x) if w > 0]
    planes = [[float(i == j) for j in range(3)]+[0., 0.] for i in range(3)]
    planes += [list(r)+[-1., 0.] for r in rows]
    dual, weight = float("inf"), None
    for active in combinations(planes, 3):
        x = _solve([[1., 1., 1., 0., 1.], *active])
        if x is not None:
            cost = max(dot(x, r) for r in rows)
            if cost < dual:
                dual, weight = cost, x
    if abs(dual-lower) > 1e-8:
        raise RuntimeError("restricted primal/dual gap")
    return lower, support, weight


@dataclass
class Solution:
    components: list
    report: dict


def graphs():
    return {(h, b): Graph(h, b) for h in BUDGETS for b in (0, 1)}


def response(bank, weights, **options):
    trees, rows = {}, []
    for group, graph in bank.items():
        value, trees[group] = graph.best(weights, **options)
        rows.append(value)
    return tuple(sum(v)/len(rows) for v in zip(*rows)), trees


def robust(bank, tol=1e-8, **options):
    """为均衡公开组计算一个整局固定模型的有限零和博弈解。"""
    weights = EQUAL
    payoffs, rules = [], []
    ceiling = float("inf")
    for iteration in range(1, 65):
        row, rule = response(bank, weights, **options)
        if dot(weights, row) < ceiling:
            ceiling, witness = dot(weights, row), weights
        if payoffs and ceiling-lower <= tol:
            break
        payoffs.append(row)
        rules.append(rule)
        lower, mix, weights = restricted(payoffs)
        if ceiling-lower <= tol:
            break
    else:
        raise RuntimeError("no converged game certificate")
    if ceiling+tol < lower:
        raise RuntimeError("violated dual bound")
    values = [sum(w*payoffs[i][j] for i, w in mix) for j in range(3)]
    return Solution([(w, rules[i]) for i, w in mix], dict(
        rounds=iteration, lower=lower, upper=ceiling, witness=witness,
        weights=[w for _, w in mix], success=values, columns=len(payoffs)))
