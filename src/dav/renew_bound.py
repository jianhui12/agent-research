"""冻结后均匀抽样。一个正在结算的批次，只有结清全部写入时才允许历史复核。"""
from dataclasses import dataclass
from math import ceil, expm1, isfinite, log, log1p
from .panel_risk import START, RATE, ALPHA, LAM, WARM

L = -log(ALPHA)
OFFSET = START+L/LAM


def limit(n):
    return OFFSET+RATE*n


def price(m, k, eta):
    """无固定项时，每发现一笔真实误写须付的最小对数费用。"""
    if not (type(m) is int and type(k) is int and 1 <= k <= m and 0 < eta and isfinite(eta)):
        raise ValueError("design")
    if m == k:
        return eta
    x = -(m/k)*expm1(-eta)
    if x >= 1:
        raise ValueError("insufficient sample")
    return -log1p(-x)


@dataclass(frozen=True)
class Plan:
    m: int
    k: int
    eta: float
    cost: float
    prior: int = 0
    refresh: bool = False


class Certificate:
    def __init__(self):
        self.n = self.closed = self.known = self.bad = 0
        self.lam, self.bill, self.upper = LAM, 0., 0.
        self.pending = None

    @property
    def cash(self):
        return limit(self.n)-self.upper

    def allowed(self):
        return self.cash >= 1-RATE+1e-10 and not (self.pending and self.pending.refresh)

    def write(self):
        if not self.allowed():
            raise RuntimeError("unsafe write")
        self.n += 1
        self.upper += 1

    def batch(self, k):
        if self.pending or self.n == self.closed:
            raise RuntimeError("no fresh batch")
        m = self.n-self.closed
        fee = price(m, k, self.lam) if k else 0.
        self.pending = Plan(m, k, self.lam, fee)
        return self.pending

    def renew(self, k, eta):
        if self.pending or self.n != self.closed:
            raise RuntimeError("outstanding history")
        m = self.n-self.known
        fee = price(m, k, eta)
        self.pending = Plan(m, k, eta, fee, self.bad, True)
        return self.pending

    def target(self, h, tolerance=0):
        """若新增命中不超过 tolerance，至少获得 h 次写入。返回线性价格族的最小 k（边界留数值裕量）。"""
        if self.pending or self.n != self.closed or type(h) is not int or h < 1:
            raise ValueError("target")
        if type(tolerance) is not int or tolerance < 0:
            raise ValueError("tolerance")
        m = self.n-self.known
        r = limit(self.n)-(1-RATE)*h
        gap = self.bill+L-self.lam*r
        if m <= 0 or r <= self.bad or gap <= 0:
            return None
        w = r-self.bad
        if tolerance > w:
            return None
        if not tolerance:
            eta = (gap+1e-8)/w
            return min(m, int(m*(-expm1(-eta)))+1), eta
        # k=m 时用全查后的确定计数，其余用伯努利 KL 反解最小样本。
        p = tolerance/w
        lo, hi = int(m*p), m
        while hi-lo > 1:
            k = (lo+hi)//2
            q = k/m
            value = w*(p*log(p/q)+(1-p)*log((1-p)/(1-q)))
            if value >= gap+1e-8:
                hi = k
            else:
                lo = k
        return hi, log((1-p)/(1-hi/m)) if hi < m else LAM

    def settle(self, plan, hits):
        if self.pending is not plan or plan is None:
            raise ValueError("delivery mismatch")
        if type(hits) is not int or not 0 <= hits <= plan.k:
            raise ValueError("hits")
        if plan.refresh:
            self.bill += plan.eta*plan.prior
            self.lam += plan.eta
        else:
            self.closed += plan.m
        self.bill += plan.cost*hits if plan.k else plan.eta*plan.m
        self.bad += hits
        self.known += plan.k
        self.pending = None
        self.upper = min(self.upper, (self.bill+L)/self.lam+self.n-self.closed)
        if self.n == self.known:
            self.upper = min(self.upper, float(self.bad))
        assert self.cash >= -1e-8 and isfinite(self.bill)


def example():
    c = Certificate()
    while c.allowed():
        c.write()
    c.settle(c.batch(0), 0)
    before = c.cash
    # 只演示没有任何外源标记时，如何以小批随机复核解锁。
    k, eta = c.target(64, 1)
    c.settle(c.renew(k, eta), 1)
    return dict(writes=c.n, before=before, fee=c.bill, k=k, eta=eta,
                after=c.cash, allowed=int(c.cash/(1-RATE)), warm=WARM)


if __name__ == "__main__":
    import json
    print(json.dumps(example(), separators=(",", ":"), sort_keys=True))
