"""有限核查名额下，按后继分支的可达性调整每次检验。"""
from math import ceil, log, log1p


def minimum(wealth, q):
    if not (0 < q < 1 and 0 < wealth <= 1):
        raise ValueError("test")
    return 0 if wealth == 1 else max(1, ceil(log(wealth)/log1p(-q)-1e-11))


def successors(e, q, design, slots, reserve=0.):
    """e 是尚未开放时的归一化证据。返回正确报告、报错时的两个后继。"""
    if not (0 < e < 1 and 0 < q < 1 and 0 <= design <= q and slots > 0):
        raise ValueError("design")
    floor = (1-q)**(slots-1)
    # 令报告坏后的证据尽量接近设计值，同时保留能在期限内开放的分支。
    low, high = max(0., (e-(1-q))/q), e
    if e >= floor:
        low = max(low, floor)
    elif e >= (1-q)*floor:
        high = min(high, max(0., (e-(1-q)*floor)/q))
    bad = min(high, max(low, reserve, e*design/q))
    if bad == e:
        return e, e
    good = min(1., (e-q*bad)/(1-q))
    if bad == low and low == (e-(1-q))/q and low > 0:
        good = 1.
    return good, bad


class Unlock:
    """只收收费的报告，当前待测客户的真实偏好、修复时间、环境均不可见。"""
    def __init__(self, arm, j, horizon, alpha=.02, threshold=.10, sensitivity=.75):
        if j < 1 or horizon < 1:
            raise ValueError("epoch")
        self.arm, self.j, self.horizon = arm, j, horizon
        self.q = threshold*sensitivity
        if not (0 < self.q < 1 and 0 < alpha < 1):
            raise ValueError("limits")
        if self.q <= .009 and arm not in ("streak", "v90"):
            raise ValueError("danger threshold must exceed fixed design rates")
        self.alpha = alpha/(j*(j+1))
        self.e = self.alpha
        self.active = 0.
        self.streak = self.used = self.hits = 0
        self.fault = .04
        self.next = 0
        self.open = False
        self.last = False
        self.preserve = arm in ("bridge","save","short","lean","wide","target","single","loose")

    def need(self):
        if self.open:
            return 0
        if self.arm in ("v90", "streak"):
            return 1
        return minimum(self.e, self.q) if self.e > 0 else self.horizon+1

    def observe(self, tick, y, slots):
        if self.open or y not in (0, 1) or self.used >= self.horizon or slots <= 0:
            raise ValueError("feedback")
        i, a = self.used+1, self.arm
        if a == "streak":
            self.open = self.streak+1 >= 14 and not y
        elif a in ("v90", "flat", "fast", "pace", "matched"):
            # v90 按每次 .05 和 .30 单独运行。另三臂改用同一稳健阈值与跨期分配。
            q, alt = (.30, .018) if a == "v90" else (self.q, .009)
            if a == "matched":
                alt = .0045
            part = .5 if i == 1 else .5/max(1, self.horizon-1)
            self.active = (self.active+part)*(alt/q if y else (1-alt)/(1-q))
            total = self.active+.5*(self.horizon-i)/max(1, self.horizon-1)
            self.e = (.05 if a == "v90" else self.alpha)*total
            self.open = self.e >= 1
        elif a == "fixed":
            self.e *= .009/self.q if y else .991/(1-self.q)
            self.open = self.e >= 1
        else:
            # 结果到来前的后验只决定设计值，绝不降低检验所用的危险阈值。
            design = .0045 if self.preserve else .0045+(.88*self.q-.0045)*self.fault
            if a in ("plain","single"):
                self.e *= design/self.q if y else (1-design)/(1-self.q)
            else:
                lower = self.alpha*.57**(1+self.hits) if self.preserve else 0.
                pair = successors(self.e, self.q, design, 100000 if a=="loose" else slots, lower)
                self.e = pair[int(y)]
            self.open = self.e >= 1
        self.used = i
        self.hits += y
        self.streak = 0 if y else self.streak+1
        # 报告为坏时降低后续探测密度，避免短时耗尽。尚有希望快速恢复时收紧间距。
        prior = .007+.938*self.fault
        p, h = (.009, .18) if y else (.991, .82)
        self.fault = prior*h/(prior*h+(1-prior)*p)
        self.last = bool(y)
        if a in ("bridge","short","lean","wide","target","wait","matched","single","loose"):
            # 只在得到坏报告后稀疏探测。换期时预测与检验一同重置。
            gap = (320 if a == "short" else 960 if a in ("wide","matched","single","loose") else 688) if y else 0
        elif a in ("flat", "v90", "streak"):
            gap = 24
        elif a in ("fixed", "fast", "dense"):
            gap = 0
        else:
            gap = int(6*self.fault+100*self.fault**2) if y else int(16*self.fault)
        self.next = tick+gap

    def time(self, tick, room, until, lag=8):
        """预定窗口内至多可拿到的样本数。一次仅允许一份在途探测。"""
        if self.open or room < 1 or until <= tick or lag <= 0:
            return False
        slots = min(room, (until-1-tick)//lag)
        if slots < 1 or slots < self.need():
            return False
        return tick >= self.next or (self.arm not in ("flat", "v90", "streak") and
                                     slots <= self.need()+2)


def illustration():
    q = .075
    return dict(first=minimum(.01,q), fourth=minimum(.001,q),
                pair=successors(.01,q,.009,60),
                more=successors(.01,q,.009,62))


if __name__ == "__main__":
    import json
    print(json.dumps(illustration(), separators=(",", ":"), sort_keys=True))
