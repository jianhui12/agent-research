"""按轮分配失败概率的对照。原批次证书不中断，旧单用超几何尾概率反演。"""
from math import comb, floor, isfinite, log

from .renew_bound import Certificate, LAM, RATE, Plan, limit


BASE_LOG = -log(.04)


def _excluded(n, k, y, x, j):
    """在总错数 x 下，P(Y<=y) 是否至多为 1/[100 j(j+1)]。"""
    if y < k+x-n:
        return True
    if y >= min(k, x):
        return False
    # 超几何交集大小对抽查集合和错单集合对称。用较小集合计算组合数。
    k, x = min(k, x), max(k, x)
    den = comb(n, k)
    scale = 100*j*(j+1)
    start = max(0, k+x-n)
    term = comb(x, start)*comb(n-x, k-start)
    total = term
    for i in range(start, y):
        if scale*total > den:
            return False
        term = term*(x-i)*(k-i)//((i+1)*(n-x-k+i+1))
        total += term
    return scale*total <= den


def exact_upper(n, k, hits, j):
    """第 j 轮复核前 n 笔未知订单中的总错数上界，包含抽中的 hits。"""
    if (any(type(v) is not int for v in (n, k, hits, j))
            or j < 1 or not 0 <= hits <= k <= n):
        raise ValueError("invalid hypergeometric design")
    lo, hi = hits, n-k+hits+1
    while hi-lo > 1:
        x = (hi+lo)//2
        if _excluded(n, k, hits, x, j):
            hi = x
        else:
            lo = x
    return lo


class Spending(Certificate):
    """与 Certificate 共享票据、在途限制和写入规则。复核不会改变普通批次指数。"""

    def __init__(self):
        super().__init__()
        self.rounds = 0

    def target(self, h, tolerance=0):
        if (self.pending or self.n != self.closed or type(h) is not int or h < 1
                or type(tolerance) is not int or tolerance < 0):
            raise ValueError("target")
        n = self.n-self.known
        ceiling = limit(self.n)-(1-RATE)*h-1e-8
        allowed = floor(ceiling)-self.bad
        if (n <= 0 or self.upper <= ceiling or allowed < tolerance or allowed >= n):
            return None
        # 排除 allowed+1 笔错误即能保证上界。先倍增寻找小样本解。
        def enough(k):
            return _excluded(n, k, tolerance, allowed+1, self.rounds+1)

        lo, hi = tolerance, tolerance+1
        while hi < n and not enough(hi):
            lo, hi = hi, min(n, 2*hi)
        while hi-lo > 1:
            k = (lo+hi)//2
            if enough(k):
                hi = k
            else:
                lo = k
        return hi, LAM

    def renew(self, k, eta):
        if self.pending or self.n != self.closed:
            raise RuntimeError("outstanding history")
        n = self.n-self.known
        if type(k) is not int or not 1 <= k <= n or not (eta > 0 and isfinite(eta)):
            raise ValueError("design")
        self.rounds += 1
        self.pending = Plan(n, k, eta, 0., self.bad, True)
        return self.pending

    def settle(self, plan, hits):
        if self.pending is not plan or plan is None:
            raise ValueError("delivery mismatch")
        if type(hits) is not int or not 0 <= hits <= plan.k:
            raise ValueError("hits")
        if plan.refresh:
            old = exact_upper(plan.m, plan.k, hits, self.rounds)
            self.upper = min(self.upper, plan.prior+old)
        else:
            self.closed += plan.m
            self.bill += plan.cost*hits if plan.k else plan.eta*plan.m
            prefix = (self.bill+BASE_LOG)/self.lam
            self.upper = min(self.upper, prefix+self.n-self.closed)
        self.bad += hits
        self.known += plan.k
        self.pending = None
        self.upper = min(self.upper, self.n-self.known+self.bad)
        assert self.cash >= -1e-8 and isfinite(self.bill)
