"""独立审计已冻结响应树的成功概率。仅以获批后新增配送要求的概率为自变量。"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, inf, isfinite, nextafter

from .revise_model import kernel, prior


_REPLIES = {"P": {"same", "change"}, "V": {"clear", "unsure", "change"},
            "A": {"yes", "change", "amend"}}


def _index(tree, budget):
    """验证所有显式分支，允许共享子树。未列出的分支按停止处理。"""
    nodes = {}
    seen = set()

    def enter(node, left, ticket):
        key = (id(node), left, ticket)
        if key in seen:
            return
        seen.add(key)
        if not isinstance(node, dict) or set(node)-{"a", "next"}:
            raise ValueError("invalid node")
        a, edges = node.get("a"), node.get("next", {})
        if not isinstance(a, str) or not isinstance(edges, dict):
            raise ValueError("invalid action or branches")
        if a in ("S", "W"):
            if edges or (a == "W" and (not ticket or left < 2)):
                raise ValueError("write requires adjacent yes and receipt budget")
        else:
            if left <= 0 or a not in _REPLIES or not set(edges) <= _REPLIES[a]:
                raise ValueError("invalid reply or exhausted budget")
            if a == "A" and ticket:
                raise ValueError("approval with live ticket")
            for event, child in edges.items():
                enter(child, left-1, event == "yes")
        nodes[id(node)] = (a, {e: id(child) for e, child in edges.items()})

    enter(tree, budget, False)
    return nodes


def _law(weights):
    if any(not isfinite(p) or p < 0 for p in weights):
        raise ValueError("invalid probabilities")
    raw = tuple(map(F, weights))
    total = sum(raw)
    if abs(total-1) > F(1, 10**12):
        raise ValueError("probabilities must sum to one")
    return tuple(p/total for p in raw)


def probability(tree, model, band, budget, *, exact=False):
    """返回 budget 阶 Bernstein 系数。先验与响应表逐行按有理数归一化。"""
    if type(budget) is not int or budget < 1 or type(band) is not int or band not in (0, 1):
        raise ValueError("invalid group")
    nodes = _index(tree, budget)
    weights = _law(prior(model, band))
    if len(weights) != 8:
        raise ValueError("invalid prior")

    @lru_cache(None)
    def law(a, k, mute):
        p = kernel(model, a, k, mute)
        rows = tuple(zip(p, _law(tuple(p.values()))))
        for event, mass in rows:
            if mass and event != "quit":
                if (event not in _REPLIES[a] or event == "amend"
                        or (event == "change" and k == 0)):
                    raise ValueError("invalid kernel response")
        return rows

    @lru_cache(None)
    def visit(uid, k, mute, amended):
        # 每项 (i,j,w) 表示 w r^i (1-r)^j。仅展开树中有成功可能的响应。
        a, edges = nodes[uid]
        if a == "S":
            return ()
        if a == "W":
            return () if k else ((0, 0, F(1)),)
        out = {}
        for event, mass in law(a, k, mute):
            if not mass or event == "quit":
                continue
            if event == "yes" and amended < 2:
                options = (("yes", 0, 1), ("amend", 1, 0))
            else:
                options = ((event, 0, 0),)
            for reply, di, dj in options:
                if reply not in edges:
                    continue
                child = visit(edges[reply], k-int(reply == "change"), mute, amended+di)
                for i, j, w in child:
                    term = (i+di, j+dj)
                    out[term] = out.get(term, 0) + mass*w
        return tuple((i, j, v) for (i, j), v in out.items())

    sums = {}
    for state, p in enumerate(weights):
        if p:
            for i, j, w in visit(id(tree), state//2, state % 2, 0):
                sums[i, j] = sums.get((i, j), 0) + p*w
    # 用 (r + 1-r)^(budget-i-j) 补齐次数，无须枚举未来审批或额外随机变量。
    c = [F(0)]*(budget+1)
    for (i, j), w in sums.items():
        for t in range(i, budget-j+1):
            c[t] += w*comb(budget-i-j, t-i)/comb(budget, t)
    return tuple(c) if exact else tuple(map(float, c))


def _points(coeffs):
    c = tuple(coeffs)
    if not c or not all(map(isfinite, c)):
        raise ValueError("expected nonempty finite coefficients")
    return tuple(map(F, c))


def elevate(coeffs, degree, *, exact=False):
    """把同一多项式提升到目标阶数，以便对不同预算按共同的 r 加权。"""
    row = _points(coeffs)
    if type(degree) is not int or degree < len(row)-1:
        raise ValueError("degree cannot decrease")
    for n in range(len(row), degree+1):
        row = (row[0],) + tuple((i*row[i-1]+(n-i)*row[i])/n for i in range(1, n)) + (row[-1],)
    return row if exact else tuple(map(float, row))


def value(coeffs, r):
    """在指定变更率求值，返回一个浮点数。"""
    if not 0 <= r <= 1:
        raise ValueError("rate outside [0,1]")
    r = F(r)
    row = _points(coeffs)
    while len(row) > 1:
        row = tuple((1-r)*x+r*y for x, y in zip(row, row[1:]))
    return float(row[0])


def bounds(coeffs, depth=8):
    """给定系数多项式在 [0,1] 上的最小值下界及二分网格最小值上界。"""
    if type(depth) is not int or depth < 0:
        raise ValueError("depth must be a nonnegative integer")

    def segment(row, left):
        low, hit = min(row), min(row[0], row[-1])
        if left == 0 or low == hit:
            return low, hit
        l, r = [row[0]], [row[-1]]
        while len(row) > 1:
            row = tuple((x+y)/2 for x, y in zip(row, row[1:]))
            l.append(row[0])
            r.append(row[-1])
        a, b = segment(tuple(l), left-1)
        c, d = segment(tuple(reversed(r)), left-1)
        return min(a, c), min(b, d)

    lower, upper = segment(_points(coeffs), depth)
    lo, hi = float(lower), float(upper)
    return (nextafter(lo, -inf) if lo > lower else lo,
            nextafter(hi, inf) if hi < upper else hi)
