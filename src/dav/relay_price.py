"""允许每批有固定费用。按有限总体内最坏整数错误数精确定价。"""
from functools import lru_cache
from math import exp, expm1, log1p
from .renew_bound import Plan, RATE, price
from .relay_bank import Proxy


def guard(m, lam, b):
    if type(m) is not int or m<1 or not 0 < lam < 1 or not 0 <= b <= 30:
        raise ValueError("domain")
    c = -expm1(-b)
    mode = min(m,max(0,int(m/c-1/lam))) if b else m
    # x=m 单列可避免极大价格下的相消。
    def score(x):
        return (lam*m-b if x==m else lam*x+log1p(-c*x/m)), x
    return max(score(x) for x in range(mode,min(m,mode+1)+1))


@lru_cache(maxsize=4000)
def quote(m, lam, predicted=.0075):
    if not 0 < predicted < 1:
        raise ValueError("design")
    lo, hi = 0., 30.
    for _ in range(52):
        mid = (lo+hi)/2
        _, x = guard(m,lam,mid)
        tilted = x*exp(-mid)/(m-x+x*exp(-mid))
        if tilted > predicted:
            lo = mid
        else:
            hi = mid
    payment, _ = guard(m,lam,hi)
    return payment+1e-10, hi


@lru_cache(maxsize=512)
def capacity(lam, sensitivity, exact):
    # 相同预测值、斜率和平均费用预算，取离散范围内可行的最大单抽批次。
    p=.0075
    for m in range(int(1.22/lam), 0, -1):
        if exact:
            a,b = quote(m,lam,p)
        elif m*(-expm1(-lam))<1:
            a,b = 0.,price(m,1,lam)
        else:
            continue
        if a+p*b <= .84*RATE*m*lam*sensitivity:
            return m
    return 1


class Budget(Proxy):
    def __init__(self, exact=True):
        super().__init__(slope=.0108)
        self.exact = exact
        self.base = 0.

    def size(self, room, flexible=True):
        return capacity(self.lam, self.s, self.exact)

    def batch(self,k):
        if not self.exact or not k:
            self.base = 0.
            return super().batch(k)
        if self.pending or self.n==self.closed or k!=1:
            raise ValueError("need a new single draw")
        m = self.n-self.closed
        self.base, b = quote(m,self.lam)
        self.pending = Plan(m,1,self.lam,b)
        return self.pending

    def settle(self,plan,hits):
        if plan is not self.pending or plan is None or type(hits) is not int or not 0<=hits<=plan.k:
            raise ValueError("receipt")
        if not plan.refresh:
            self.bill += self.base
            self.base = 0.
        return super().settle(plan,hits)


if __name__ == "__main__":
    import json
    print(json.dumps({m:quote(m,.0108) for m in (64,90,100,104,110)},sort_keys=True))
