"""独立机制复验。只允许重启侦测，不重置累计风险账。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from random import Random
import json

from .stream_external import External
from .stream_guard import Alarm
from .stream_hold import Limits, N, REPS, interval
from .stream_pair import Online, Plan


class Cycle(Online):
    def __init__(self, draw, reset=True):
        super().__init__(Plan(retire=False), draw)
        self.reset = reset
        self.stops = []
        self.start_epoch()

    def start_epoch(self):
        j = len(self.stops)+1
        alpha = .05/(j*(j+1))
        self.alarms = {r: Alarm(alpha=alpha/6) for r in range(2, 5)}
        self.pairs = {r: Alarm(.97, .88, alpha/6) for r in range(2, 5)}
        self.up = Alarm(.40, .10, alpha)
        self.armed = False

    def begin(self):
        if self.reset and self.up.flag is not None:
            self.stops.append(self.up.flag)
            self.start_epoch()
        if sum(a.flag is not None for a in self.alarms.values()) >= 2:
            self.armed = True
        super().begin()

    def observe(self, before, action, event):
        super().observe(before, action, event)
        if self.armed and action == "C" and event != "quit":
            # 留存时“漏检”作为反向检验的成功事件。
            self.up.update("clear" if event == "fixed" else "fixed", self.clock)


BASE = dict(both=Plan(), two=Plan(fixed=2, sentinel=0.), three=Plan(fixed=3, sentinel=0.),
            pair=Plan(sentinel=0., old=False), exit=Plan(robust=True))
KINDS = ("ramp", "return", "missing")
KEYS = ("success", "wrong", "writes", "steps", "controls", "amended_ok", "double_ok",
        "audits", "budgeted", "tail_ok", "tail_wrong", "below", "violation", "paid")


def check(kind, seed, arm, n=N):
    toss = Random(seed*71+11).random
    size = Random(seed*29+7)
    a = Online(BASE[arm], toss) if arm in BASE else Cycle(toss, arm == "restart")
    t = Counter()
    limit = Limits(n)
    for i in range(n):
        env = External(i, seed, kind, size.randint(8, 12))
        a.begin()
        v = env.view()
        while not v["done"]:
            action = a.action(v)
            answer = env.step(action)
            a.observe(v, action, answer)
            v = env.view()
        m = env.metrics()
        t.update(m)
        limit(i, m)
        if i >= 3584:
            t["tail_ok"] += m["success"]
            t["tail_wrong"] += m["wrong"]
        if (t["writes"] != a.guard.writes or a.guard.floor < -1e-8 or t["blocked"]
                or t["stale"] or t["receipt"] != t["writes"]):
            raise AssertionError("execution contract")
        if t["wrong"] > a.guard.upper()+1e-9:
            t["violation"] = 1
    t.update(audits=a.guard.audit, paid=round(a.guard.paid, 5),
             below=int(t["writes"] < 2271), budgeted=limit.joint_cap)
    return [t[k] for k in KEYS]+[getattr(a, "stops", [])]


def trial(arg):
    j, k = arg
    kind = KINDS[j]
    arms = ("both", "exit", "two") if kind == "missing" else (*BASE, "watch", "restart")
    return {arm: check(kind, 116981+100*j+k, arm) for arm in arms}


def main():
    jobs = [(j, k) for j in range(3) for k in range(REPS)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(trial, jobs))
    out = dict(n=N, keys=KEYS+("resets",), data={}, ci={})
    for j, kind in enumerate(KINDS):
        data = rows[REPS*j:REPS*(j+1)]
        out["data"][kind] = {a: [r[a] for r in data] for a in data[0]}
        ci = out["ci"][kind] = {}
        for x, y in (("both", "two"), ("both", "three"), ("restart", "watch"),
                     ("restart", "both"), ("exit", "both")):
            if x in data[0] and y in data[0]:
                ci[x+"-"+y] = {metric: interval([100*(r[x][KEYS.index(metric)]-
                            r[y][KEYS.index(metric)])/d for r in data])
                            for metric, d in (("success", N), ("wrong", N), ("tail_ok", N-3584))}
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
