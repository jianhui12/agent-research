"""只看公开事件的两种序贯统计。检测与安全控制彼此独立。"""
from math import expm1, log, log1p

LAMBDA = .055
SLOPE = .065
START = 25.
DELTA = .05
SENSITIVITY = .46


class Alarm:
    """首次穿越时锁定，未知变点先验 w_j=1/(j(j+1))。"""

    def __init__(self, p0=.85, p1=.55, alpha=.05/3):
        if not 0 < p1 < p0 < 1 or not 0 < alpha < 1:
            raise ValueError("invalid e-process")
        self.p0, self.p1, self.alpha = p0, p1, alpha
        self.n = self.hits = 0
        self.capital = 0.
        self.flag = None
        self.peak = 1.

    def update(self, event, clock):
        if event == "quit":
            return
        if event not in ("fixed", "clear", "unsure"):
            raise ValueError("requires a retained old-version check")
        self.n += 1
        self.hits += event == "fixed"
        if self.flag is not None:
            return
        factor = self.p1/self.p0 if event == "fixed" else (1-self.p1)/(1-self.p0)
        n = self.n
        self.capital = (self.capital+1/(n*(n+1)))*factor
        score = self.capital+1/(n+1)
        self.peak = max(self.peak, score)
        if score >= 1/self.alpha:
            self.flag = clock


def charges(a, robust=False, lam=LAMBDA):
    """抽查发现修订和抽查时退出对累计误写上界的增量。"""
    if not 0 < a <= 1 or not 0 < lam < 1:
        raise ValueError("bad rate")
    z = (1-a)/a*expm1(lam)
    g = SENSITIVITY if robust else SENSITIVITY*.85
    if z >= g:
        raise ValueError("audit inclusion too small")
    return -log1p(-z/g)/lam, -log1p(-z)/lam if robust else 0.


class Guard:
    """非平稳流的记账器。只接收公开响应，不读取错误标签。"""

    def __init__(self, robust=False):
        self.robust = robust
        self.audit = self.writes = self.hits = self.exits = self.raised = 0
        self.paid = 0.
        self.floor = START

    @property
    def balance(self):
        return START+SLOPE*self.writes-self.paid

    def quote(self, requested):
        if not 0 <= requested <= 1:
            raise ValueError("invalid requested chance")
        g = SENSITIVITY if self.robust else SENSITIVITY*.85
        # 预留舍入裕量。上调抽查率只使用此前公开记录。
        headroom = max(0., .35*self.balance-1e-8)
        p = expm1(LAMBDA)/(expm1(LAMBDA)-g*expm1(-LAMBDA*headroom))
        return min(1., max(requested, p+1e-12))

    def register(self, a, event, requested=0.):
        hit, leave = charges(a, self.robust)
        if hit > self.balance+1e-10:
            raise ValueError("would overdraw")
        if event == "written":
            if a == 1.:
                raise ValueError("audit certain")
            self.writes += 1
        elif event in ("change", "clear", "unsure", "quit"):
            self.audit += 1
            self.hits += event == "change"
            self.exits += event == "quit"
            self.paid += hit if event == "change" else leave if event == "quit" else 0.
        else:
            raise ValueError("not an inspection outcome")
        self.raised += a > requested+1e-8
        self.floor = min(self.floor, self.balance)

    def structural(self, changes):
        if changes != 3:
            raise ValueError("no structural evidence")
        self.writes += 1

    def upper(self, delta=DELTA):
        if not 0 < delta < 1:
            raise ValueError("invalid confidence")
        return min(self.writes, self.paid-log(delta)/LAMBDA)
