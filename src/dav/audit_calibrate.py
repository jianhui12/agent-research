"""从核查分支的偏差预测另一条分支的累计误写。"""
from dataclasses import dataclass
from math import log
import json

from .audit_policy import Policy, Service
from .audit_run import stream, SCENES


class Residual:
    def __init__(self, eta=.009):
        if eta <= 0:
            raise ValueError("gain")
        self.s, self.eta = 0., eta

    def forecast(self, raw):
        if not 0 <= raw <= 1:
            raise ValueError("base forecast")
        return min(1., max(0., raw+self.eta*self.s))

    def update(self, forecast, p, event, key):
        if not .08 <= p <= 1.:
            raise ValueError("no support")
        if event != "written":
            hit = event != "clean" if key == "any" else event in (key, "both")
            self.s += (1-p)/p*(hit-forecast)

    def width(self, n, delta=.05, theta=.015):
        if n < 0 or not 0 < delta < 1 or not 0 < theta < 3/11.5:
            raise ValueError("invalid bound")
        return (1/self.eta+11.5+log(2/delta)/theta+
                theta*11.5*n/(2*(1-theta*11.5/3)))


@dataclass(frozen=True)
class Method(Policy):
    labels: bool = True
    feedback: bool = True
    route: bool = True
    slack: bool = False
    eta: float = .009


class Calibrated(Service):
    def __init__(self, policy, n, cap, draw):
        super().__init__(policy, n, cap, draw)
        self.resid = {k: Residual(policy.eta) for k in ("any", "old", "new")}
        self.count = 0

    def estimate(self, raw, key):
        return self.resid[key].forecast(raw) if self.policy.feedback else raw

    def choose(self):
        t, v = self.h["T"], self.h["V"]
        # 只有已核实后仍存在旧需求时，才用首次核实的差异大幅改变渠道。
        old = self.estimate(t.old/t.mass, "old") if self.policy.labels else self.estimate(t.risk(), "any")
        change = (t.first < .44 and old > .065 and v.first-t.first > .12)
        explore = .12 if t.first < .44 else .018
        use_v = self.policy.route and (change != (self.draw() < explore))
        h = v if use_v else t
        if self.policy.labels:
            pressure = self.estimate(h.old/h.mass, "old")
        else:
            pressure = self.estimate(h.risk(), "any")
        depth = 2+int(pressure > .045 or self.book.cash < 22)
        return ("V" if use_v else "T"), depth

    def action(self, view):
        if (self.policy.slack and not view["done"] and not view["ticket"] and
                not view["written"] and view["left"] == 3 and not self.prior and
                self.clears >= 1 and self.book.cash > 65):
            return "A"
        return super().action(view)

    def predict(self):
        h = self.h[self.channel]
        self.uncorrected = super().predict()
        self.marks = {"any": self.estimate(self.uncorrected, "any")}
        if self.policy.labels:
            self.marks.update(old=self.estimate(h.old/h.mass, "old"),
                              new=self.estimate(h.new/h.mass, "new"))
        return self.marks["any"]

    def observe(self, before, op, event, after):
        if op in ("I", "W") and self.plan is not None and self.plan.p > 0:
            self.count += 1
            if self.policy.feedback:
                for k, val in self.marks.items():
                    self.resid[k].update(val, self.plan.p, event, k)
        if op == "I" and not self.policy.labels and event in ("old", "both", "new"):
            event = "old"  # 合并所有错配来源，只保留一位错误标记。
        super().observe(before, op, event, after)


def main():
    variants = dict(joint=Method(), slack=Method(slack=True), slow=Method(eta=.003),
                    fast=Method(eta=.02), binary=Method(labels=False),
                    raw=Method(feedback=False), neutral=Method(route=False))
    keys = ("success", "wrong", "audits", "steps", "limited", "score_n", "score_sum",
            "score_bad", "score_sq", "violation")
    data = {}
    for j, name in enumerate(SCENES):
        data[name] = {}
        for arm, method in variants.items():
            row = stream(name, 117601+j, 4096, method, 512, factory=Calibrated)
            data[name][arm] = [round(row[k], 7) for k in keys]
    print(json.dumps(dict(n=4096, keys=keys, data=data), separators=(",", ":")))


if __name__ == "__main__":
    main()
