"""公开事件接口。一次 Service 用于整条流，策略从不接触评分器或环境对象。"""
from dataclasses import dataclass

from .stream_guard import Alarm, Guard


@dataclass(frozen=True)
class Rule:
    clears: int = 1
    sentinel: float = .24
    sample: float = .16
    adapt: bool = False
    pressure: bool = False
    renew: bool = True
    robust: bool = False
    guarded: bool = True

    def __post_init__(self):
        if self.clears not in (1, 2, 3) or not 0 <= self.sentinel <= 1 or not 0 <= self.sample <= 1:
            raise ValueError("invalid policy")


class Service:
    def __init__(self, rule, draw):
        self.rule, self.draw = rule, draw
        self.guard = Guard(rule.robust)
        self.alarms = {r: Alarm() for r in (2, 3, 4)}
        self.clock = self.renewals = self.recovered = 0

    def begin(self):
        self.clock += 1
        self.changes = self.clears = self.turn = self.approved = 0
        self.stamp = self.price = None
        u = self.draw()
        s = self.rule.sentinel
        self.target = 2+int(3*u/s) if u < s else 0

    def need(self):
        if self.changes == 3:
            return 0
        # 先看本次证据来自哪一轮。第一次通过的版本不因后轮报警加问。
        exposed = self.turn >= 2 and self.turn > self.clears
        alert = self.rule.adapt and any(a.flag is not None for a in self.alarms.values())
        scarce = self.rule.pressure and self.guard.quote(self.rule.sample) > .30
        return max(self.rule.clears, 1+int(exposed and alert)+int(exposed and scarce))

    def action(self, view):
        if view["done"]:
            raise ValueError("order ended")
        if view["written"]:
            return "R"
        b = view["left"]
        if view["ticket"]:
            if b < 2 or self.stamp != (b, view["version"], view["values"]):
                return "S"
            if self.changes == 3 or not self.rule.guarded:
                return "W"
            self.price = self.guard.quote(self.rule.sample)
            return "V" if self.draw() < self.price else "W"
        if b < 3 or (self.approved and not self.rule.renew):
            return "S"
        if not self.approved and self.changes and self.turn < self.target and b >= 4:
            return "C" if self.turn+1 == self.target else "V"
        if self.clears >= self.need():
            return "A"
        return "V" if b >= 4 else "S"

    def observe(self, before, action, event):
        if event == "blocked":
            raise RuntimeError("invalid operation")
        if self.price is not None:
            if not before["ticket"] or action not in ("V", "W"):
                raise RuntimeError("inclusion mismatch")
            self.guard.register(self.price, event, self.rule.sample)
            self.price = None
        elif event == "written" and self.rule.guarded:
            self.guard.structural(self.changes)
        self.stamp = None
        self.turn += action in ("V", "C")
        if action == "C":
            self.alarms[self.turn].update(event, self.clock)
        if event == "change":
            self.changes += 1
            self.clears = 0
        if action == "V":
            if event == "clear":
                self.clears += 1
            elif event == "unsure":
                self.clears = 0
        if action == "A" and event in ("yes", "amend"):
            self.renewals += self.approved > 0
            self.approved += 1
            if event == "yes":
                self.stamp = (before["left"]-1, before["version"], before["values"])
        if event == "written" and self.approved > 1:
            self.recovered += 1
