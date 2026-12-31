"""可信抽签的误写上界、延迟预留和联合判决分层区间。仅用 Python 标准库。"""
from dataclasses import dataclass
from math import ceil, exp, expm1, isfinite, log, log1p

RATE, START, LAM, SENS, FPR, ALPHA = .055, 150., .008, .90, .015, .05
WARM = ceil((START-log(ALPHA)/LAM)/(.10-RATE))


def _check(p, s, lam):
    if not (0 <= p <= 1 and 0 < s <= 1 and 0 < lam <= 1):
        raise ValueError("probability or exponent")


def lower(p, f=FPR, lam=LAM):
    """每笔减 b，只在已收到 bad 时加 c。"""
    _check(p, 1., lam)
    if not 0 <= f < exp(-lam):
        raise ValueError("specificity too low for equalizer")
    if p == 0:
        return 0., 0.
    g = expm1(lam)/(1-f*exp(lam))
    return log1p(f*g)/lam, log1p(g/p)/lam


def price(p, cap, q=0., s=SENS, lam=LAM):
    """在 0<=c<=cap 内，最小化 b+p*q*c。q 只用于效率。"""
    _check(p, s, lam)
    if not (0 <= q <= 1 and isfinite(cap) and cap >= 0):
        raise ValueError("quote")
    if p == 0 or q >= s or cap == 0:
        return 1., 0.
    if p*s == 1:
        c = min(1., cap)
    else:
        # 解 b'(c)+pq=0，与 b(c)=0、可用余额上限取小。
        c = cap
        if -expm1(-lam) < p*s:
            c = min(c, -log1p(expm1(-lam)/(p*s))/lam)
        if q:
            c = min(c, log(s*(1-p*q)/(q*(1-p*s)))/lam)
    return max(0., 1+log1p(p*s*expm1(-lam*c))/lam), c


@dataclass(frozen=True)
class Quote:
    p: float
    b: float
    c: float


class Ledger:
    def __init__(self, quota, mode="reserve"):
        if type(quota) is not int or quota < 0 or mode not in ("reserve", "late", "free"):
            raise ValueError("ledger")
        self.mode, self.quota = mode, quota
        self.spent = self.n = self.d = 0
        self.open = {}
        self.peak = 0
        self.low = START
        self.paid = 0.

    @property
    def cash(self):
        return START+RATE*self.n-self.d

    @property
    def bound(self):
        return min(self.n, self.d-log(ALPHA)/LAM)

    def quote(self, request, q):
        if not 0 <= request <= 1:
            raise ValueError("request")
        room = self.cash + RATE
        if self.mode == "free":
            return Quote(0., 0., 0.)
        if room < 1.:
            return None
        p = request if self.spent < self.quota else 0.
        if self.mode == "late":
            cap = 1e4  # 不安全的延迟记账消融
        else:
            cap = room-1.
            # 余额有限时提高抽样概率，余款瘫痪前可给出较小的 c。
            if p and cap > 0:
                p = max(p, min(1., expm1(-LAM)/(SENS*expm1(-LAM*cap))))
        b, c = price(p, cap, q)
        return Quote(p, b, c)

    def post(self, key, quote, u):
        """只在 W 已确定执行后用独立 u 一次入账。"""
        if not (0 <= u < 1) or key in self.open:
            raise ValueError("coin or duplicate")
        a = u < quote.p
        if a and self.spent >= self.quota:
            raise ValueError("quota")
        self.d += quote.b
        self.n += 1
        if a:
            self.spent += 1
            self.open[key] = quote.c
            self.peak = max(self.peak, len(self.open))
            if self.mode != "late":
                self.d += quote.c
        self.low = min(self.low, self.cash)
        if self.mode == "reserve" and self.cash < -1e-7:
            raise AssertionError("overdraft")
        return a

    def settle(self, key, label):
        if label not in ("bad", "missing", "clean"):
            raise ValueError("unknown reference")
        c = self.open.pop(key)
        if self.mode == "late":
            self.d += c*(label != "clean")
        elif label == "clean":
            self.d -= c
        self.paid += c*(label != "clean")
        self.low = min(self.low, self.cash)


class Interval:
    """对历史子流的双侧界；预先指定分组数及两侧总错误概率。"""
    def __init__(self, groups=3, alpha=.05, lam=LAM):
        if not (groups >= 1 and 0 < alpha < 1 and 0 < lam <= 1):
            raise ValueError("interval")
        self.upper = log(2*groups/alpha)/lam
        self.lower = -self.upper
        self.n = 0
        self.lam = lam

    def add(self, p, selected):
        b, c = price(p, 10000., lam=self.lam)
        d, e = lower(p, lam=self.lam)
        self.n += 1
        self.upper += b+c*selected
        self.lower -= d
        return (c, e)

    def arrive(self, stake, label):
        c, e = stake
        self.upper -= c*(label == "clean")
        self.lower += e*(label == "bad")

    def bounds(self):
        return max(0., self.lower), min(float(self.n), self.upper)


def demo():
    out = []
    for p in (0., .005, .01, .015625, .02, .04, 1.):
        b, c = price(p, 149., .04)
        out.append(dict(p=p, b=b, c=c, cost=b+p*.04*c,
                        mgf=exp(LAM*(1-b))*(1+p*SENS*expm1(-LAM*c))))
    return dict(warm=WARM, cost=out)


if __name__ == "__main__":
    import json
    print(json.dumps(demo()))
