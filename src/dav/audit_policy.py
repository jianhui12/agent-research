"""单流服务。只接受公开视图、操作响应及独立审计原快照的有限反馈。"""
from dataclasses import dataclass
from math import expm1

from .audit_price import Account, LAM


@dataclass(frozen=True)
class Policy:
    mode: str = "source"
    pace: bool = True
    renew: bool = True
    gate: bool = True

    def __post_init__(self):
        if self.mode not in ("t1", "t2", "t3", "t4", "v2", "source", "binary",
                             "neutral", "public", "source3"):
            raise ValueError("mode")


class History:
    """在获批并进入抽签的候选中估计查出各类问题的概率。"""
    def __init__(self):
        self.mass, self.hits, self.new, self.old = 36., 1.6, 0., 1.6
        self.first = .5

    def add(self, p, result):
        if p <= 0:
            return
        weight = 1/p
        self.mass = .962*self.mass+weight
        self.hits = .962*self.hits+weight*(result != "clean")
        self.old = .962*self.old+weight*(result in ("old", "both"))
        self.new = .962*self.new+weight*(result in ("new", "both"))

    def risk(self):
        return self.hits/self.mass


class Service:
    def __init__(self, policy, n, cap, draw):
        self.policy, self.n, self.draw = policy, n, draw
        self.book = Account(cap)
        self.clock = self.v_count = self.depth = self.refused = self.renewals = 0
        self.h = {"V": History(), "T": History()}
        self.by_depth = {k: History() for k in (1, 2, 3, 4)}
        self.left_at = None

    def choose(self):
        mode = self.policy.mode
        if mode[0] in ("t", "v") and len(mode) == 2:
            return mode[0].upper(), int(mode[1])
        t, v = self.h["T"], self.h["V"]
        gain = v.first-t.first
        if mode == "public":
            return ("V" if gain > .18 or self.draw() < .08 else "T"), 2
        # 默认中性，有旧要求积压并且 V 更容易更正时切换。
        extra = 0 if mode == "binary" else v.new/v.mass
        switch = gain > .19+min(.24, extra) and (
            t.risk() > .064 or v.risk()+.04 < t.risk())
        if mode == "neutral":
            channel = "T"
        else:
            channel = ("V" if switch else "T") if self.draw() >= .08 else (
                       "T" if switch else "V")
        h = self.h[channel]
        old = h.risk() if mode == "binary" else h.old/h.mass
        need = 2+int(old > .045 or self.book.cash < 21.)
        if old > .12 and mode != "source3":
            need = 4
        return channel, need

    def begin(self):
        self.clock += 1
        self.channel, self.target = self.choose()
        self.depth += self.target
        self.v_count += self.channel == "V"
        self.turn = self.clears = self.prior = 0
        self.token = self.plan = self.cert = None
        self.pred = self.ticketed = None

    def action(self, view):
        left = view["left"]
        if view["done"]:
            raise ValueError("already terminal")
        if view["written"]:
            return "R"
        if view["ticket"]:
            if left < 2 or self.token != (view["values"], view["version"], left):
                return "S"
            if self.cert is not None:
                return "W" if view["values"][:6] == self.cert else "S"
            return self.gate()
        if left < 3 or (self.prior and not self.policy.renew):
            return "S"
        if self.cert is not None or self.clears >= self.target:
            return "A"
        return self.channel if left >= 4 else "S"

    def predict(self):
        z = self.by_depth[self.target].risk()
        return .6*self.h[self.channel].risk()+.4*z

    def gate(self):
        b = self.book
        if not self.policy.gate:
            return "W"
        room = max(1, self.n-self.clock+1)
        r = min(.50, b.left/room)
        request = max(.08, 1.03*r) if self.policy.pace else .135
        if self.policy.pace and b.left:
            e = expm1(LAM)
            request = max(request, e/(e-expm1(-LAM*.53*b.cash)))
        q = self.predict()
        self.plan = b.quote(request, q)
        if self.plan is None or (self.policy.pace and self.plan.p > 0.
                                 and self.draw()*self.plan.p > 1.55*r):
            self.refused += 1
            self.plan = None
            return "S"
        self.pred = q
        return "I" if self.draw() < self.plan.p else "W"

    def observe(self, before, op, event, after):
        if event == "blocked":
            raise RuntimeError("invalid action")
        self.token = None
        if op in ("T", "V"):
            h = self.h[op]
            if self.turn == 0 and event != "quit":
                h.first = .958*h.first+.042*(event == "change")
            self.turn += 1
            self.clears = self.clears+1 if event == "clear" else 0
        if op == "A" and event in ("yes", "amend"):
            self.renewals += int(self.prior > 0 and event == "yes")
            self.prior += 1
            if event == "yes":
                self.token = (before["values"], before["version"], before["left"]-1)
        if op in ("W", "I") and self.policy.gate:
            if self.cert is not None:
                if op != "W" or event != "written":
                    raise RuntimeError("certificate")
                self.book.post(None, "certified")
                return
            plan = self.plan
            if plan is None:
                raise RuntimeError("missing audit draw")
            self.book.post(plan, event)
            self.ticketed = (self.pred, plan.p, event)
            if op == "I":
                if not self.book.left and self.left_at is None:
                    self.left_at = self.clock
                self.h[self.channel].add(plan.p, event)
                self.by_depth[self.target].add(plan.p, event)
                if event != "missing":
                    self.cert = after["values"][:6]
            self.plan = None
