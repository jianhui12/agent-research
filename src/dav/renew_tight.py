"""v79 对照只将外部裁定检出率由 .9 对齐为 1。"""
from math import expm1
from .panel_prefix import Prefix
from .panel_risk import LAM, RATE, START, Quote, price


class Tight(Prefix):
    def quote(self, request, q):
        if not 0 <= request <= 1:
            raise ValueError("request")
        if self.cash+RATE < 1.:
            return None
        p = request if self.spent < self.quota else 0.
        cleared = START+RATE*self.n-self.d+sum(self.open.values())
        cap = min(200., max(38., .62*cleared))
        if p:
            p = max(p, expm1(-LAM)/expm1(-LAM*cap))
        b, c = price(p, cap, q, s=1.)
        return Quote(p, b, c)
