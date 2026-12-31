"""确定性硬预算的多段失真核实。观察只来自已经购买的核实。"""
import json
from collections import deque
from functools import lru_cache
from itertools import accumulate


def _domain(n, k, b, l):
    if (any(type(i) is not int for i in (n, k, b, l))
            or not (0 <= k <= n and 0 <= l <= n and b >= 0)):
        raise ValueError("invalid horizon, budget or fault envelope")


def _least(hi, predicate):
    lo = -1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid
    return hi


def minimax(n, k, b, l):
    """总长不超过 l、段数不超过 b 的失真，精确最坏漏数。"""
    _domain(n, k, b, l)
    if not b:
        return 0
    u = n - k

    def possible(m):
        s, r = divmod(m, b)
        return k >= l - m and u <= (k - l + m + 2) * s + r

    return _least(min(l, u), possible)


def _gaps(n, k, b, l, m):
    u = n - k
    if m >= min(u, l) or not b:
        width, extra = divmod(u, k + 1)
        return tuple(width + (i < extra) for i in range(k + 1))
    s, r = divmod(m, b)
    return (s + r,) + tuple(max(0, min(s, u - r - j * s)) for j in range(1, k + 1))


def _certificate(n, k, targets):
    """返回满足全部 (b,l,m) 的最小可行前缀和。None 表示矛盾。"""
    u = n - k
    cap = [u] * (k + 2)
    edges = [[] for _ in cap]
    for b, l, m in targets:
        if not b or m >= min(u, l):
            continue
        q = k - l + m + 1
        if q < b:
            return None
        cap[b] = min(cap[b], m)
        edges[b - 1].append((q, u - m))
    p = [0] * (k + 1) + [u]
    queue = deque(range(k + 2))
    pending = [True] * (k + 2)

    def lift(j, v):
        if v > cap[j]:
            return False
        if v > p[j]:
            p[j] = v
            if not pending[j]:
                pending[j] = True
                queue.append(j)
        return True

    while queue:
        i = queue.popleft()
        pending[i] = False
        if i <= k and not lift(i + 1, p[i]):
            return None
        for j in (i - 1, i + 1):
            if 1 <= j <= k and not lift(j, (p[j - 1] + p[j + 1] + 1) // 2):
                return None
        for j, w in edges[i]:
            if not lift(j, p[i] + w):
                return None
    return tuple(p)


def _loss(p, b, l):
    """给定非增块长度的前缀和，计算精确最坏漏数。"""
    if not b:
        return 0
    k, u = len(p) - 2, p[-1]

    def possible(m):
        q = k - l + m + 1
        return q >= b and max(p[b], p[b - 1] + u - p[q]) <= m

    return _least(min(l, u), possible)


@lru_cache(maxsize=128)
def _plan(n, k, pairs):
    if not pairs:
        raise ValueError("empty class family")
    best = tuple(minimax(n, k, b, l) for b, l in pairs)

    def solve(e):
        return _certificate(n, k, ((b, l, v + e) for (b, l), v in zip(pairs, best)))

    regret = _least(n - k, lambda e: solve(e) is not None)
    p = solve(regret)
    curve = tuple(_loss(p, b, l) for b, l in pairs)
    gaps = tuple(y - x for x, y in zip(p, p[1:]))
    assert max(a - v for a, v in zip(curve, best)) == regret
    return gaps, best, curve, regret


class _Run:
    """净核实推进一个跳过块，命中则逐笔追查。先 ask 再 update。"""

    def __init__(self, gaps):
        self.gaps = gaps
        self.left = len(gaps) - 1
        self.n = self.left + sum(gaps)
        self.tick = self.clean = 0
        self.skip = gaps[0]
        self.pending = None

    def ask(self):
        if self.pending is not None or self.tick >= self.n:
            raise ValueError("step out of order")
        self.pending = self.left > 0 and self.skip == 0
        return self.pending

    def update(self, hit):
        if self.pending is None:
            raise ValueError("ask first")
        if self.pending:
            if hit not in (False, True):
                raise ValueError("a purchased check requires a binary answer")
            self.left -= 1
            if not hit:
                self.clean += 1
                self.skip = self.gaps[self.clean]
        else:
            if hit is not None:
                raise ValueError("unpaid answer")
            if self.skip:
                self.skip -= 1
        self.tick += 1
        self.pending = None


class Schedule(_Run):
    """已知两个上限，起止时间及实际次数未知。"""

    def __init__(self, n, k, b, l):
        self.bound = minimax(n, k, b, l)
        super().__init__(_gaps(n, k, b, l, self.bound))


class Family(_Run):
    """对任意有限类族最小化相对于各类极小极大值的最大加性差。"""

    def __init__(self, n, k, pairs):
        self.pairs = tuple((b, l) for b, l in pairs)
        for b, l in self.pairs:
            _domain(n, k, b, l)
        gaps, self.best, self.curve, self.regret = _plan(n, k, self.pairs)
        self.bound = max(self.curve)
        super().__init__(gaps)


class Robust(Family):
    """上限族 (1,l),...,(b,l)，curve[0] 对应单段。"""

    def __init__(self, n, k, b, l):
        _domain(n, k, b, l)
        super().__init__(n, k, ((j, l) for j in range(1, b + 1)))


def witness(gaps, b, l):
    """从已排成非增序的核实间隔构造一条达到最坏损失的固定二元带。"""
    p = tuple(accumulate(gaps, initial=0))
    value = _loss(p, b, l)
    a = _Run(gaps)
    if not value:
        return (0,) * a.n
    q = max(0, a.left - l + value)
    merged = gaps[:q] + (p[-1] - p[q],)
    take = set(sorted(range(q + 1), key=lambda j: -merged[j])[:b])
    miss = 0
    word = []
    for _ in range(a.n):
        buy = a.ask()
        bad = miss < value and (a.clean >= q or (not buy and a.clean in take))
        a.update(bad if buy else None)
        word.append(int(bad))
        miss += int(bad and not buy)
    assert miss == value and sum(word) <= l
    assert sum(x and not y for x, y in zip(word, [0] + word)) <= b
    return tuple(word)


def trial():
    out = []
    for n, k, b, l in ((48, 24, 8, 16), (168, 84, 8, 56), (64, 16, 6, 26)):
        a = Robust(n, k, b, l)
        rows = []
        for (j, h), v in zip(a.pairs, a.curve):
            w = witness(a.gaps, j, h)
            run = Robust(n, k, b, l)
            miss = 0
            for x in w:
                buy = run.ask()
                miss += x * (not buy)
                run.update(x if buy else None)
            assert run.left == 0 and miss == v
            rows.append([sum(w), sum(x and not y for x, y in zip(w, (0,) + w)), miss])
        out.append(dict(params=[n, k, b, l], best=a.best, curve=a.curve, gaps=a.gaps,
                        regret=a.regret, witnesses=rows))
    z = Family(48, 24, ((b, l) for b in range(1, 9) for l in range(1, 49)))
    return dict(fixed_length=out, varying_length=dict(n=48, k=24, classes=len(z.pairs),
                                                      regret=z.regret, gaps=z.gaps))


if __name__ == "__main__":
    print(json.dumps(trial(), sort_keys=True, separators=(",", ":")))
