"""审批选择、部分识别与不可逆提交的统计界。仅使用标准库。"""
from math import log, log1p, expm1, nextafter


def _prob(*xs):
    if not all(0 <= x <= 1 for x in xs):
        raise ValueError("probability outside [0,1]")


def complete(values):
    return len(values) == 6 and all(type(v) is int and 0 <= v <= 2 for v in values)


def channel(q, a1, a0):
    """分别返回批准概率、错误批准联合概率、获批条件错配率。"""
    _prob(q, a1, a0)
    bad = q * a1
    mass = bad + (1 - q) * a0
    return mass, bad, bad / mass if mass else None


def joint_bounds(q, mass):
    _prob(q, mass)
    return max(0, q + mass - 1), min(q, mass)


def envelope(q, a1, a0):
    """要求矩形区间内所有情形下批准概率为正。"""
    for low, high in (q, a1, a0):
        _prob(low, high)
        if low > high:
            raise ValueError("reversed interval")
    if not all(channel(p, a1[0], a0[0])[0] for p in q):
        raise ValueError("no guaranteed approval support")
    return channel(q[0], a1[0], a0[1])[2], channel(q[1], a1[1], a0[0])[2]


def upper(k, n, alpha):
    """单侧 Chernoff 上界。无观测返回1，二分时保留偏大的端点。"""
    if (type(n) is not int or type(k) is not int or not 0 <= k <= n
            or not 0 < alpha < 1):
        raise ValueError("invalid count or tail")
    if k == n:
        return 1.0
    threshold = -log(alpha) / n
    if k == 0:
        return nextafter(-expm1(-threshold), 1.)
    x = lo = k / n
    hi = 1.
    for _ in range(60):
        y = (lo + hi) * .5
        if not lo < y < hi:
            break
        d = x * log(x/y) + (1-x) * (log1p(-x) - log1p(-y))
        if d >= threshold:
            hi = y
        else:
            lo = y
    return hi


def inflate(u, odds=2.):
    _prob(u)
    if not 1 <= odds < float("inf"):
        raise ValueError("expected finite odds multiplier >= 1")
    return u * odds / (1 + (odds-1) * u)
