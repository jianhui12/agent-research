"""对每个历史前缀的风险上界取交集。只保留最早未决记录以来的后缀。"""
from collections import deque
from math import expm1
from .panel_risk import Ledger, Quote, LAM, RATE, SENS, START, ALPHA, price
from math import log


class Prefix(Ledger):
    def __init__(self, quota, hedge=False):
        super().__init__(quota)
        self.hedge = hedge
        self.mode = "prefix"
        self.entries = deque()
        self.fixed = self.excess = 0.
        self.releases = 0

    @property
    def cash(self):
        return START+RATE*self.n-self.d+self.excess

    @property
    def bound(self):
        return min(self.n, self.d-self.excess-log(ALPHA)/LAM)

    def quote(self, request, q):
        if not 0 <= request <= 1:
            raise ValueError("request")
        if self.cash+RATE < 1.:
            return None
        p = request if self.spent < self.quota else 0.
        # 这是假设在途反馈都 clean 时的余额，仅用于分配抽查名额。
        cleared = START+RATE*self.n-self.d+sum(self.open.values())
        cap = min(200., max(38., .62*cleared))
        if self.hedge:
            cap = min(200., max(1.2, (cleared-1)/3))
        if p:
            p = max(p, expm1(-LAM)/(SENS*expm1(-LAM*cap)))
        b, c = price(p, cap, q)
        return Quote(p, b, c)

    def post(self, key, quote, u):
        before = self.low
        a = super().post(key, quote, u)
        v = quote.b-1+a*quote.c
        self.excess = max(0., self.excess+v)
        if self.open:
            self.entries.append((key, quote.b-1))
        else:
            self.fixed = self.excess
        self.low = min(before, self.cash)
        if self.low < -1e-7:
            raise AssertionError("prefix overdraft")
        self.releases += self.excess > 1e-7
        return a

    def settle(self, key, label):
        c = self.open[key]
        super().settle(key, label)
        # 已知非 clean 的费用并入该笔固定项，仍保留在最早未决点之后。
        if label != "clean":
            for j, (k, v) in enumerate(self.entries):
                if k == key:
                    self.entries[j] = (k, v+c)
                    break
            else:
                raise AssertionError("missing history")
        while self.entries and self.entries[0][0] not in self.open:
            k, inc = self.entries.popleft()
            self.fixed = max(0., self.fixed+inc)
        e = self.fixed
        for k, v in self.entries:
            e = max(0., e+v+self.open.get(k, 0.))
        self.excess = e
        self.low = min(self.low, self.cash)
