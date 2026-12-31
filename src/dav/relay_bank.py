"""跨期继承的受污染历史证书。只有抽查报告被观察，不能把已查正确当成真实正确。"""
from math import expm1, log, log1p
from .renew_bound import limit, RATE, L
from .renew_branch import Branch, GAMMA, envelope


class Proxy(Branch):
    def __init__(self, sensitivity=.75, extra=6., alpha=.025, slope=.012):
        if not (0 < sensitivity <= 1 and extra >= 0 and 0 < alpha <= .05 and 0 < slope <= .1):
            raise ValueError("assumptions")
        super().__init__()
        self.s, self.extra = sensitivity, extra
        self.lam, self.bill = slope, -log(alpha)-L
        self.report_upper = 0.

    def settle(self, plan, hits):
        if self.pending is not plan or plan is None or type(hits) is not int or not 0 <= hits <= plan.k:
            raise ValueError("mismatched evidence")
        # 在代理报告的坐标中更新。误写上界单独对已关闭前缀作逆变换。
        if plan.refresh:
            if hits == 0:
                self.lam += plan.eta
                self.bill += plan.eta*plan.prior+plan.cost
            else:
                self.bill -= log1p(-GAMMA)
        else:
            self.closed += plan.m
            self.report_upper += plan.m
            self.bill += plan.cost*hits if plan.k else plan.eta*plan.m
        self.known += plan.k
        self.bad += hits
        self.pending = None
        self.report_upper = min(self.report_upper, (self.bill+L)/self.lam,
                                self.closed-self.known+self.bad)
        bound = (self.report_upper+self.extra)/self.s + self.n-self.closed
        self.upper = min(self.upper, bound)
        assert self.cash >= -1e-8

    def target(self, h=48):
        if self.pending or self.n != self.closed or not isinstance(h, int) or h <= 0:
            raise ValueError("history")
        n = self.n-self.known
        t = self.s*(limit(self.n)-(1-RATE)*h)-self.extra
        w = t-self.bad
        gap = self.bill+L-self.lam*t-log(GAMMA)+1e-7
        if n <= 0 or w <= 0 or gap <= 0 or w >= n:
            return None

        def best(k):
            a = n-int(w)
            eta = min(.1, -log1p(-k/a)) if k < a else .1
            return eta, eta*w-envelope(n, k, eta)
        low, high = 0, n
        while high-low > 1:
            k = (low+high)//2
            if best(k)[1] >= gap:
                high = k
            else:
                low = k
        eta, maximum = best(high)
        if maximum < gap:
            return None
        lo = 0.
        for _ in range(42):
            mid = (lo+eta)/2
            if mid*w-envelope(n, high, mid) >= gap:
                eta = mid
            else:
                lo = mid
        return high, eta

    def size(self, room, flexible=True):
        # 价格限制为当下余额与未来 48 笔余量的函数。没有可用名额时沿用逐笔冻结。
        den = -expm1(-self.lam)
        cap = int(.96/den)
        if not flexible:
            return max(1, min(cap, 48))
        budget = max(12., self.cash-48.)
        k = int(-expm1(-budget*self.lam*self.s)/den)
        return max(8, min(cap, max(k, int(.58/den) if room < 90 else 8)))


def example():
    b = Proxy()
    while b.allowed():
        b.write()
    b.settle(b.batch(0), 0)
    k, eta = b.target()
    b.settle(b.renew(k, eta), 0)
    return dict(n=b.n, k=k, eta=eta, space=int(b.cash/(1-RATE)),
                true_limit=b.upper, reports=b.report_upper)


if __name__ == "__main__":
    import json
    print(json.dumps(example(), sort_keys=True, separators=(",", ":")))
