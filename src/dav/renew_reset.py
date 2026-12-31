"""精确重审旧单，以另外分配的失败概率为后续新批次启动证书。"""
from dataclasses import dataclass
from math import floor, isfinite, log

from .renew_bound import RATE, limit, price
from .renew_spend import Spending, _excluded, exact_upper


def _cut(j):
    return log(100*j*(j+1))


@dataclass
class _Stream:
    lam: float
    bill: float
    cut: float


class Restart(Spending):
    """初始证书用 3%，每轮旧单和后缀各用 1%/[j(j+1)]。"""

    def __init__(self):
        super().__init__()
        self._streams = [_Stream(self.lam, self.bill, -log(.03))]

    def target(self, h, tolerance=0):
        if (self.pending or self.n != self.closed or type(h) is not int or h < 1
                or type(tolerance) is not int or tolerance < 0):
            raise ValueError("target")
        n = self.n-self.known
        t = limit(self.n)-(1-RATE)*h-1e-8
        spare = t-self.bad-tolerance
        if n <= 0 or self.upper <= t or spare < 0:
            return None
        j = self.rounds+1
        cut = _cut(j)
        # 首轮通常取 .014。限制新批次的最低抽查率，尽量提前覆盖后缀罚项。
        eta = max(self.lam, min(.022, max(.014, cut/min(380., max(1., .8*spare)))))
        extra = min(cut/eta, .8*spare)
        z = floor(t-self.bad-extra)
        if z < tolerance or z >= n:
            return None

        def enough(k):
            return _excluded(n, k, tolerance, z+1, j)

        lo, hi = tolerance, tolerance+1
        while hi < n and not enough(hi):
            lo, hi = hi, min(n, 2*hi)
        while hi-lo > 1:
            k = (lo+hi)//2
            if enough(k):
                hi = k
            else:
                lo = k
        return hi, eta

    def settle(self, plan, hits):
        if self.pending is not plan or plan is None:
            raise ValueError("delivery mismatch")
        if type(hits) is not int or not 0 <= hits <= plan.k:
            raise ValueError("hits")
        if plan.refresh:
            old = plan.prior+exact_upper(plan.m, plan.k, hits, self.rounds)
            self.upper = min(self.upper, old)
            # 新账从已证实的历史上界起步，旧账继续保留，绝不冲销既往错误。
            self.lam = max(self.lam, plan.eta)
            self._streams.append(_Stream(self.lam, self.lam*self.upper, _cut(self.rounds)))
        else:
            self.closed += plan.m
            for stream in self._streams:
                # 指数非降，新批次的抽样率同时满足此前所有证书。
                if plan.k:
                    stream.bill += price(plan.m, plan.k, stream.lam)*hits
                else:
                    stream.bill += stream.lam*plan.m
                prefix = (stream.bill+stream.cut)/stream.lam
                self.upper = min(self.upper, prefix+self.n-self.closed)
        self.bill = self._streams[-1].bill
        self.bad += hits
        self.known += plan.k
        self.pending = None
        self.upper = min(self.upper, self.n-self.known+self.bad)
        assert self.cash >= -1e-8 and isfinite(self.bill)
