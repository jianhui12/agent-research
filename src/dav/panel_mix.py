"""原写入时预测、收到回溯才更新。同一通道不同时持有两笔未决记录。"""
from math import exp, log

FLOOR, SHARE = .01, .004
BASE = (.018, .035, .08)


class Lanes:
    def __init__(self):
        self.weights = []
        self.busy = set()
        self.held = {}
        self.loss = 0.
        self.totals = [0.]*3
        self.count = self.max_busy = 0

    def forecast(self, trigger, group, recent):
        j = next((i for i in range(len(self.weights)) if i not in self.busy), len(self.weights))
        w = self.weights[j] if j < len(self.weights) else (1/3,)*3
        public = (.004, .019, .055)[group]+.30*max(0., .68-trigger)
        xs = BASE[group], recent, public
        pred = sum(a*b for a, b in zip(w, xs))
        return pred, (j, xs, pred)

    def assign(self, i, p, token):
        j, xs, pred = token
        if not FLOOR <= p <= 1 or i in self.held or j in self.busy:
            raise ValueError("probability or outstanding")
        if j == len(self.weights):
            self.weights.append((1/3,)*3)
        self.busy.add(j)
        self.held[i] = j, xs, pred, FLOOR/p
        self.max_busy = max(self.max_busy, len(self.busy))

    def update(self, i, y):
        j, xs, pred, factor = self.held.pop(i)
        self.busy.remove(j)
        self.count += 1
        self.loss += factor*(pred-y)**2
        v = []
        for k, (x, w) in enumerate(zip(xs, self.weights[j])):
            loss = factor*(x-y)**2
            self.totals[k] += loss
            v.append(w*exp(-.5*loss))
        s = sum(v)
        self.weights[j] = tuple((1-SHARE)*a/s+SHARE/3 for a in v)

    def regret(self):
        if self.held:
            raise RuntimeError("outstanding")
        lanes = len(self.weights)
        bound = 2*(lanes*log(3)-(self.count-lanes)*log(1-SHARE))
        return self.loss-min(self.totals), bound
