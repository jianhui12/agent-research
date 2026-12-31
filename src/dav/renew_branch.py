"""只在复核零命中时提高历史权重。非零命中支付预定的固定失败费。"""
from math import ceil, expm1, fsum, log, log1p
from .renew_bound import Certificate, Plan, L, RATE, limit

GAMMA = .65


def log_zero(n, k, x):
    if x+k > n:
        return -float("inf")
    x, k = min(x, k), max(x, k)
    return fsum(log1p(-k/(n-i)) for i in range(x))


def envelope(n, k, eta):
    """log P_x(Y=0)+eta*x 为凹序列。加数值裕量。"""
    if not (0 < k <= n and 0 < eta <= 1):
        raise ValueError("design")
    loc = max(0, min(n-k, ceil(n-k/(-expm1(-eta)))))
    return max(eta*x+log_zero(n, k, x)
               for x in range(max(0, loc-1), min(n-k, loc+1)+1))+1e-9


class Branch(Certificate):
    def target(self, h, tolerance=0):
        if self.pending or self.n != self.closed or h < 1 or tolerance:
            raise ValueError("target")
        n = self.n-self.known
        t = limit(self.n)-(1-RATE)*h
        w = t-self.bad
        gap = self.bill+L-self.lam*t-log(GAMMA)+1e-7
        if n <= 0 or w <= 0 or gap <= 0 or w >= n:
            return None
        # 比较相邻整数的差分，求使 eta*w-psi 最大的斜率。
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
        for _ in range(40):
            mid = (lo+eta)*.5
            if mid*w-envelope(n, high, mid) >= gap:
                eta = mid
            else:
                lo = mid
        return high, eta

    def renew(self, k, eta):
        if self.pending or self.n != self.closed:
            raise RuntimeError("not settled")
        n = self.n-self.known
        self.pending = Plan(n, k, eta, envelope(n, k, eta)-log(GAMMA), self.bad, True)
        return self.pending

    def settle(self, plan, hits):
        if plan is not self.pending or plan is None or type(hits) is not int or not 0 <= hits <= plan.k:
            raise ValueError("receipt")
        if not plan.refresh:
            return super().settle(plan, hits)
        if hits == 0:
            self.lam += plan.eta
            self.bill += plan.eta*plan.prior+plan.cost
        else:
            self.bill -= log1p(-GAMMA)
        self.known += plan.k
        self.bad += hits
        self.pending = None
        self.upper = min(self.upper, (self.bill+L)/self.lam, self.n-self.known+self.bad)
