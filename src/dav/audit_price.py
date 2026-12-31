"""独立审计机会有限时，按两种动作共同分摊上界。"""
from math import exp, expm1, log, log1p, ceil
from typing import NamedTuple
import json

SLOPE = .065
START = 32.
LAM = .042
DELTA = .05
INTERCEPT = START-log(DELTA)/LAM
WARM = ceil(INTERCEPT/(.10-SLOPE))
LABELS = ("old", "new", "both", "missing", "clean")


class Price(NamedTuple):
    p: float
    direct: float
    hit: float


def price(p, predicted, limit, ceiling=1.):
    """给定抽中率和单次命中扣费上限，最小化预测扣费。"""
    if not 0 <= p <= 1 or not 0 <= predicted <= 1 or not limit >= 0 or not 0 <= ceiling <= 1:
        raise ValueError("invalid pricing inputs")
    if p == 0.:
        if ceiling < 1.:
            raise ValueError("no feasible direct charge")
        return Price(p, 1., 0.)
    if p == 1.:
        return Price(p, 0., 0.)
    tail = min(1., -p*expm1(-LAM*limit)/(1-p))
    lo = 1-log1p(tail)/LAM
    opt = 1+log((1-p)+p*predicted)/LAM
    if ceiling+1e-12 < lo:
        raise ValueError("infeasible charges")
    b = min(ceiling, max(0., lo, opt)+1e-12)
    z = (1-p)*expm1(LAM*(1-b))/p
    if not 0 <= z < 1:
        raise ArithmeticError("invalid boundary")
    return Price(p, b, -log1p(-z)/LAM)


class Account:
    def __init__(self, cap):
        if type(cap) is not int or cap < 0:
            raise ValueError("audit slots")
        self.cap = self.left = cap
        self.paid = self.blind = 0.
        self.writes = self.missing = self.hits = self.safe = 0
        self.floor = START

    @property
    def cash(self):
        return START+SLOPE*self.writes-self.paid

    def quote(self, requested, q):
        # 不足一笔时仍可用高概率抽查，不能违反审计总量上限。
        k = self.cash
        if self.left == 0:
            return price(0., q, 0.) if k+SLOPE >= 1.0000001 else None
        if not 0 < requested <= 1:
            raise ValueError("positive inclusion required")
        limit = max(0., .55*k-1e-8)
        if k < 1.:
            e = expm1(LAM)
            requested = max(requested, min(1., e/(e-expm1(-LAM*limit))+1e-10))
        return price(requested, q, limit, min(1., k+SLOPE-1e-8))

    def post(self, plan, result):
        if plan is None:
            if result != "certified":
                raise ValueError("missing certificate")
            self.writes += 1
            self.safe += 1
        elif result == "written" and plan.p < 1.:
            self.writes += 1
            self.paid += plan.direct
            self.blind += plan.direct
        elif result in LABELS and plan.p > 0. and self.left > 0:
            self.left -= 1
            self.paid += plan.hit if result != "clean" else 0.
            self.hits += result != "clean"
            self.missing += result == "missing"
        else:
            raise ValueError("illegal ledger event")
        if self.cash < -1e-7:
            raise ArithmeticError("negative balance")
        self.floor = min(self.floor, self.cash)

    def upper(self):
        return min(self.writes, self.paid-log(DELTA)/LAM)


def factor(plan, dirty):
    a, b, c = plan
    return (1-a)*exp(LAM*(dirty-b))+a*exp(-LAM*c*dirty)


def study():
    table = []
    for a in (0., .025, .055, .10, .20, 1.):
        for q in (.04, .8):
            plan = price(a, q, 32.)
            table.append([a, q, *plan[1:], factor(plan, 1)])
    return dict(warm=WARM, intercept=INTERCEPT, slope=SLOPE, lam=LAM, table=table,
                no_audit_limit=int(START/(1-SLOPE)))


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",", ":")))
