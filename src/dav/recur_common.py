"""终审的有限期极小极大边界。唯一外部反馈是本次抽中方案是否被否决。"""

from fractions import Fraction
from math import comb
import json


def _count(value, low=0):
    if type(value) is not int or value < low:
        raise ValueError("count out of range")
    return value


def _budget(n, k):
    if _count(k) > _count(n):
        raise ValueError("more checks than candidates")


def _prob(value):
    p = Fraction(str(value))
    if not 0 <= p <= 1:
        raise ValueError("probability out of range")
    return p


def _cdf(n, p, upto):
    """二项左尾，避免小概率差分。"""
    if upto < 0:
        return Fraction(0)
    if upto >= n or not p:
        return Fraction(1)
    if p == 1:
        return Fraction(0)
    a, b = p.numerator, p.denominator
    return Fraction(sum(comb(n, i) * a**i * (b-a)**(n-i)
                        for i in range(upto+1)), b**n)


def _tail(n, k, d, cutoff, s):
    """d 个指定位置中，抽中且检出的个数不超过 cutoff 的概率。"""
    if cutoff < 0:
        return Fraction(0)
    if cutoff >= min(d, k) or not s:
        return Fraction(1)
    total = Fraction(0)
    upper = min(k, d, cutoff if s == 1 else d)
    for hits in range(max(0, d+k-n), upper+1):
        weight = comb(k, hits) * comb(n-k, d-hits)
        total += weight * _cdf(hits, s, cutoff)
    return total / comb(n, d)


def fixed_exact(n, k, loss, alerts=1, blind=0, s=1):
    """写错 >loss 笔的最坏概率。第 alerts 次否决前须完成每笔未否决订单。"""
    _budget(n, k)
    j = min(n, _count(loss) + _count(alerts, 1))
    return _tail(n, k, max(j-_count(blind), 0), j-loss-1, _prob(s))


def fixed_risk(n, k, loss, alerts=1, blind=0, s=1):
    return float(fixed_exact(n, k, loss, alerts, blind, s))


def coin_exact(rate, loss, alerts=1, blind=0, s=1):
    """无限期独立掷币下的最坏概率。任一有限期或耗尽停写时仍是上界。"""
    j = _count(loss) + _count(alerts, 1)
    return _cdf(max(0, j-_count(blind)), _prob(rate)*_prob(s), alerts-1)


def coin_risk(rate, loss, alerts=1, blind=0, s=1):
    return float(coin_exact(rate, loss, alerts, blind, s))


def _first_true(n, accept):
    lo, hi = -1, n+1
    while lo+1 < hi:
        mid = (hi+lo)//2
        if accept(mid):
            hi = mid
        else:
            lo = mid
    return hi if hi <= n else None


def min_checks(n, loss, delta, alerts=1, blind=0, s=1):
    """给定终身误写额度和失败概率，反解固定时域内的最少核查总量。"""
    delta = _prob(delta)
    return _first_true(_count(n), lambda k:
                       fixed_exact(n, k, loss, alerts, blind, s) <= delta)


def min_loss(n, k, delta, alerts=1, blind=0, s=1):
    """给定抽签总量和失败概率，求可担保的最小累计误写额度。"""
    delta = _prob(delta)
    return _first_true(_count(n), lambda m:
                       fixed_exact(n, k, m, alerts, blind, s) <= delta)


def curve_exact(n, k, limits, blind=0, s=1):
    """非降限额下至少一次越界的最坏概率，仅针对 fixed 策略。"""
    _budget(n, k)
    limits = tuple(map(_count, limits))
    if not limits or any(x > y for x, y in zip(limits, limits[1:])):
        raise ValueError("a nonempty nondecreasing curve is required")
    blind, s = _count(blind), _prob(s)
    if min(n, blind) > limits[0]:
        return Fraction(1)
    answer = Fraction(0)
    prefixes = []
    for f, limit in enumerate(limits):
        if limit+1+f > n or f > k:
            break
        m = limit-blind
        # 在末次漏核之前，剔除已在更早时刻越界的所有前缀。
        paths = comb(m+f, f)
        for g, (old_m, old_paths) in enumerate(prefixes):
            if old_m < m:
                paths -= old_paths * comb(m-old_m-1+f-g, f-g)
        prefixes.append((m, paths))
        red = Fraction(comb(k, f), comb(n, f)) * s**f
        answer += paths * red * _tail(n-f, k-f, m+1, 0, s)
    return answer


class Gate:
    """单实例覆盖 N 个已锁定且重签的候选。任何暂时隔离后继续使用同一实例。"""

    def __init__(self, n, k, alerts=1, mode="fixed", rate=None):
        _budget(n, k)
        if mode not in ("fixed", "coin") or (mode == "fixed" and rate is not None):
            raise ValueError("choose fixed count or independent coin")
        self.n, self.k, self.alerts = n, k, _count(alerts, 1)
        self.mode = mode
        self.rate = None if rate is None else float(_prob(rate))
        if mode == "coin" and rate is None:
            raise ValueError("coin mode requires a rate")
        self.used = self.flags = self.seen = 0
        self.closed = not n or (mode == "coin" and not k)
        self._pending = None

    def _start(self):
        if self._pending is not None:
            raise RuntimeError("previous decision pending")
        return not self.closed

    def _issue(self, selected):
        self.seen += 1
        self._pending = bool(selected)
        self.used += int(self._pending)
        return self._pending

    def draw(self, u):
        """u 为新鲜私有 U[0,1)。True 抽中，False 不抽，None 已停。"""
        if not self._start():
            return None
        if not 0 <= u < 1:
            raise ValueError("uniform draw out of range")
        p = (self.k-self.used)/(self.n-self.seen) if self.mode == "fixed" else self.rate
        return self._issue(u < p)

    def draw_int(self, ticket):
        """fixed 模式的精确版本，外部以 randrange(n-seen) 生成均匀整数。"""
        if not self._start():
            return None
        if self.mode != "fixed" or _count(ticket) >= self.n-self.seen:
            raise ValueError("invalid fixed ticket")
        return self._issue(ticket < self.k-self.used)

    def finish(self, flag):
        """抽中且被否决的订单不得写入。未终审时必须传 False。"""
        if self._pending is None:
            raise RuntimeError("no decision pending")
        if flag not in (0, 1) or (flag and not self._pending):
            raise ValueError("invalid audit response")
        self.flags += int(bool(flag))
        self._pending = None
        self.closed = (self.flags >= self.alerts or self.seen == self.n
                       or (self.mode == "coin" and self.used == self.k))
        return not flag


def report():
    """精确分数用于计算，较大的表格在展示时转为小数。"""
    cuts = []
    for a in (1, 2):
        for b in (0, 2):
            for s in (0, .8, 1):
                m = min_loss(48, 24, ".05", a, b, s)
                cuts.append([a, b, s, m, min_checks(48, 4, ".05", a, b, s),
                             fixed_risk(48, 24, 4, a, b, s)])
    r = fixed_exact(48, 24, 4)
    return {
        "columns": ["alerts", "blind", "s", "loss_95", "k_95_at_4", "risk_at_4"],
        "cuts48": cuts,
        "risk4": str(r),
        "global384": fixed_risk(384, 192, 4),
        "eight_local_overshoots": float(1-(1-r)**8),
        "coin": coin_risk(".5", 4),
        "curves": [[limits, float(curve_exact(48, 24, limits))]
                   for limits in ((4,), (4, 4), (4, 6), (4, 8), (4, 8, 11))],
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True))
