"""联合两类公开证据。按版本累积核实，不确定不抹去已有的明确答复。"""
from dataclasses import dataclass
import json
from math import log

from .stream_dev import CASES, run
from .stream_guard import Alarm
from .stream_policy import Rule, Service


@dataclass(frozen=True)
class Plan(Rule):
    sentinel: float = .12
    fixed: int = 0
    old: bool = True
    pair: bool = True
    retire: bool = True
    fallback: bool = False
    threshold: float = .055

    def __post_init__(self):
        super().__post_init__()
        if self.fixed not in range(6) or not 0 < self.threshold < 1:
            raise ValueError("bad plan")


class Online(Service):
    def __init__(self, rule, draw):
        super().__init__(rule, draw)
        self.alarms = {r: Alarm(alpha=.05/6) for r in range(2, 5)}
        # Alarm 的 fixed 代表没有看到反例；clear 代表出现反例。
        self.pairs = {r: Alarm(.97, .88, .05/6) for r in range(2, 5)}
        self.activated = {}

    def begin(self):
        super().begin()
        self.evidence = 0.
        self.pending = 0
        self.hot = {r for r in self.alarms if
                    (self.rule.old and self.alarms[r].flag is not None) or
                    (self.rule.pair and self.pairs[r].flag is not None)}
        if self.rule.retire and self.target in self.hot:
            self.target = 0
        for r in self.hot:
            self.activated.setdefault(r, self.clock-1)

    def weight(self, turn):
        # 告警仅用于询问成本分配，风险证明不需要权重正确。
        degraded = min(turn, 4) in self.hot or (turn >= 2 and len(self.hot) >= 2)
        if self.rule.fallback and self.guard.balance < 38 and turn >= 2:
            degraded = True
        return -log(.45/.91 if degraded else .10)

    def need(self):
        if self.changes == 3:
            return 0
        if self.rule.fixed:
            return self.rule.fixed
        return 0 if self.evidence >= -log(self.rule.threshold) else self.clears+1

    def observe(self, before, action, event):
        if self.pending:
            witness = action == "V" and event == "change"
            self.pairs[self.pending].update("clear" if witness else "fixed", self.clock)
            self.pending = 0
        # 样本入选在看到本轮核实结果前确定，包括退出与未能继续核实。
        r = self.turn+1
        eligible = action == "V" and r in self.pairs and self.changes and not self.clears
        old = self.clears
        super().observe(before, action, event)
        if eligible:
            if event == "clear" and before["left"] > 1:
                self.pending = r
            else:
                self.pairs[r].update("fixed", self.clock)
        if event == "change":
            self.evidence = 0.
        elif action == "V" and event == "clear":
            self.evidence += self.weight(r)
        elif action == "V" and event == "unsure":
            self.clears = old


PLANS = dict(fix2=Plan(fixed=2, sentinel=0.), fix3=Plan(fixed=3, sentinel=0.),
             fix4=Plan(fixed=4, sentinel=0.), both=Plan(), pairs=Plan(old=False, sentinel=0.),
             old=Plan(pair=False), strict=Plan(threshold=.025), back=Plan(fallback=True))


def main():
    rows = {}
    for j, case in enumerate(CASES[:-1]):
        rows[case] = {}
        for arm, rule in PLANS.items():
            m = run(rule, case, 116201+j, 4096, Online)
            rows[case][arm] = [m[k] for k in ("success", "wrong", "steps", "post_success",
                                               "audit", "paid", "violation", "alarm")]
    print(json.dumps(dict(length=4096, cases=rows), separators=(",", ":")))


if __name__ == "__main__":
    main()
