"""v101。多个历史截止点与复发后有效期下的联合信息配置。

输入为私有样本等价信息，不是未校准的正确率。只解必要条件的费用松弛。
内部按输入的十进制有理数求解，输出为浮点数。
"""
from fractions import Fraction
import json

from .relay_ident import kld


def need(power, risk, good, bad):
    """单个二元备择。None 表示观察完全重叠、指定功效不可达。"""
    if not (0 < risk < power <= 1 and 0 <= good < 1 and 0 < bad < 1):
        raise ValueError("event or observation probability")
    if good >= bad:
        return None
    return kld(power, risk) / kld(good, bad)


def _vec(values, n):
    if isinstance(values, (float, int, Fraction)):
        values = [values] * n
    a = [Fraction(str(x)) for x in values]
    if len(a) != n or min(a) < 0:
        raise ValueError("nonnegative vector of matching length required")
    return a


def _load(history, current, paired):
    n = len(history)
    if not n:
        raise ValueError("empty plan")
    h = _vec(history, n)
    if h != sorted(h):
        raise ValueError("history must be cumulative")
    return n, h, _vec(current, n), _vec(paired, n)


def _plan(h, g, c, x, y, z):
    base = h[-1] + sum(g)
    value = sum(x) + sum(y) + sum(ci * zi for ci, zi in zip(c, z))
    assert 0 <= value <= base
    return dict(cost=float(value), baseline=float(base), saved=float(base - value),
                historical=list(map(float, x)), private=list(map(float, y)),
                shared=list(map(float, z)))


def allocate(history, current, paired, old=1., live=1., cost=1.):
    """私有成本各为一。每期当前信息独立到期，联合样本给出 old、live 份信息。"""
    n, h, g, u = _load(history, current, paired)
    a, b, c = (_vec(v, n) for v in (old, live, cost))
    if any(max(ai, bi) > ci for ai, bi, ci in zip(a, b, c)):
        raise ValueError("joint cost below single-purpose value")
    slack = [h[-1] - p for p in [0] + h[:-1]]
    z = [Fraction(0)] * n
    gains = [((a[i] + b[i] - c[i]) / a[i], i) for i in range(n)
             if a[i] + b[i] > c[i]]
    for _, i in sorted(gains, key=lambda pair: -pair[0]):
        z[i] = min(u[i], g[i] / b[i], min(slack[:i + 1]) / a[i])
        for j in range(i + 1):
            slack[j] -= a[i] * z[i]
    total = 0
    x, y = [], []
    for i in range(n):
        total += a[i] * z[i]
        x.append(max(0, h[i] - total))
        total += x[-1]
        y.append(g[i] - b[i] * z[i])
    assert total == h[-1]
    return _plan(h, g, c, x, y, z)


def _ends(n, ends):
    if ends is None:
        return [False] * (n - 1) + [True]
    if len(ends) != n or any(type(b) is not bool for b in ends) or not ends[-1]:
        raise ValueError("boolean ends vector must end in True")
    return ends


def bottleneck(history, starts, paired, ends=None):
    """联合信息量与费用全为一时，线性扫描找出限制最紧的历史截止点。"""
    n, h, g, u = _load(history, starts, paired)
    end = _ends(n, ends)
    released = covered = deficit = witness = 0
    for i in range(n):
        released += g[i]
        add = min(released, u[i])
        covered += add
        released -= add
        if h[i] - covered > deficit:
            deficit, witness = h[i] - covered, i + 1
        if end[i]:
            released = 0
    return dict(cost=float(sum(g) + deficit), extra=float(deficit), deadline=witness)


def _edge(graph, i, j, cap, price=0):
    # 每条残量边保存终点、剩余容量、单位费、反向边下标。
    fwd = [j, cap, price, len(graph[j])]
    graph[j].append([i, 0, -price, len(graph[i])])
    graph[i].append(fwd)
    return fwd


def _improve(graph, source, sink):
    """增广一条最小费用路径，允许撤销早先的共享安排。"""
    size = len(graph)
    dist, prev = [None] * size, [None] * size
    dist[source] = 0
    for _ in range(size - 1):
        changed = False
        for i, row in enumerate(graph):
            if dist[i] is None:
                continue
            for edge in row:
                j, cap, price, _ = edge
                if cap and (dist[j] is None or dist[i] + price < dist[j]):
                    dist[j] = dist[i] + price
                    prev[j] = i, edge
                    changed = True
        if not changed:
            break
    if dist[sink] is None or dist[sink] >= 0:
        return False
    j, path = sink, []
    while j != source:
        i, edge = prev[j]
        path.append(edge)
        j = i
        assert len(path) < size
    amount = min(edge[1] for edge in path)
    for edge in path:
        edge[1] -= amount
        graph[edge[0]][edge[3]][1] += amount
    return True


def timed(history, starts, paired, ends=None, share=1., cost=1.):
    """多复发切点。starts 为各切点新增的后缀信息要求，ends 给出每期终点。"""
    n, h, g, u = _load(history, starts, paired)
    end = _ends(n, ends)
    a, c = _vec(share, n), _vec(cost, n)
    if any(ai > ci for ai, ci in zip(a, c)):
        raise ValueError("joint cost below single-purpose value")
    s, t = 2 * n, 2 * n + 1
    graph = [[] for _ in range(2 * n + 2)]
    old, live, contact = [], [], []
    for i in range(n):
        old.append(_edge(graph, s, i, h[i] - (h[i - 1] if i else 0)))
        live.append(_edge(graph, n + i, t, g[i]))
        if i:
            _edge(graph, i, i - 1, h[-1])
            if not end[i - 1]:
                _edge(graph, n + i, n + i - 1, h[-1])
        price = c[i] / a[i] - 2 if a[i] else 0
        contact.append(_edge(graph, i, n + i, u[i] * a[i], price))
    while _improve(graph, s, t):
        pass
    z = [u[i] - contact[i][1] / a[i] if a[i] else 0 for i in range(n)]
    return _plan(h, g, c, [e[1] for e in old], [e[1] for e in live], z)


def examples():
    h, starts, u = [1, 1, 2], [1, 0, 1], [1, 1, 1]
    prices = [1.2, 1, 1.2]
    hist = [need(p, .03, .01, .06) for p in (.40, .65, .90)]
    probes = [need(.9, .02 / 3, .00898, .075)] * 3
    return dict(
        history=hist, current=probes,
        partial=allocate(hist, probes, [18, 25, 40], [.9, .75, 1], [.8, .95, .7]),
        reroute=timed(h, starts, u, cost=prices),
        stale=timed(h, [2, 0, 0], u, cost=prices),
        limited=bottleneck(h, starts, [1, 1, 0]),
        ignores_age=bottleneck(h, [2, 0, 0], [1, 1, 0]),
        overlap=need(.9, .02, .015, .015))


if __name__ == "__main__":
    print(json.dumps(examples(), sort_keys=True, separators=(",", ":"), allow_nan=False))
