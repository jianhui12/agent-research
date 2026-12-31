"""开放期真错报警与选择性漏报的分离检验。只接收已交付的独立审计。"""
from concurrent.futures import ProcessPoolExecutor
from math import log, log1p
from random import Random
import json


def _scale(epoch):
    if type(epoch) is not int or epoch < 1:
        raise ValueError("epoch starts at 1")
    return epoch * (epoch + 1)


def _check(bad, reported, control):
    if bad not in (0, 1) or reported not in (0, 1) or control not in (0, 1):
        raise ValueError("three binary labels are required")


class Gap:
    """只在已确认真错且两路判断相异时更新。自行持有的实例可跨隔离期保留。"""

    def __init__(self, epoch=1):
        self.denom = 100 * _scale(epoch)
        self.first = self.denom.bit_length()
        self.limit = self.first
        self.neg = self.streak = 0
        self.hit = False

    def add(self, bad, reported, control):
        _check(bad, reported, control)
        if not self.hit and bad and reported != control:
            if control:
                self.streak += 1
                self.hit = self.streak >= self.limit
            else:
                self.streak = 0
                self.neg += 1
                a = 1 << self.first
                b = self.denom * a * self.neg * (self.neg + 1)
                # 最小 L 使 2^-L 不超过本段额度，避免浮点取整。
                self.limit = ((b - 1) // (a - self.denom)).bit_length()
        return self.hit


def tail(i):
    """健康假设下尚未投入的起点权重。"""
    return 1. if i == 0 else 32. / (64 + i)


class Watch:
    """每次重新开放分配一个递增 epoch。任一报警锁存，后续仍可追查原因。"""

    def __init__(self, epoch=1):
        self.threshold = 25 * _scale(epoch)
        self._g = Gap(epoch)
        self.n = 0
        self.risk = self.gap = False
        self.slow = self.fast = 0.
        self.score = 1.

    def add(self, bad, reported, control):
        self.gap = self._g.add(bad, reported, control)
        self.n += 1
        if not self.risk:
            rem = tail(self.n)
            w = tail(self.n - 1) - rem
            self.slow = (self.slow + w) * (20. if bad else .90 / .995)
            self.fast = (self.fast + w) * (60. if bad else .70 / .995)
            self.score = rem + .5 * (self.slow + self.fast)
            self.risk = self.score >= self.threshold
        return self.risk or self.gap


def sufficient(start, length, epoch=1):
    """在给定区间内足以触发风险报警的真错数。length+1 表示此单项界无力。"""
    if start < 1 or length < 1:
        raise ValueError("positive audit indices")
    w = tail(start - 1) - tail(start)
    target = log(50 * _scale(epoch) / w)
    for m in range(length + 1):
        for q in (.10, .30):
            if m * log(q / .005) + (length - m) * (log1p(-q) - log1p(-.005)) >= target:
                return m
    return length + 1


PRE, POST = 128, 192
REPS, BATCH = 8192, 128
CUTS = (4, 16, 64, POST)
METHODS = ("watch", "risk", "gap", "fixed_truth", "fixed_report")
# 后段真错、业务真错检出、对照检出、独立真值漏报。普通业务误报固定为零。
CASES = {"boundary": (.005, .90, .90, 0.), "matched": (.10, .90, .90, 0.),
         "both_blind": (.10, 0., 0., 0.), "selective": (.10, 0., .90, 0.),
         "partial": (.10, .35, .90, 0.), "severe": (.30, 0., .90, 0.),
         "gold_blind": (.30, 0., .90, 1.)}


def _batch(job):
    scene, seed = job
    rng = Random(f"crest112/watch/{seed}")
    rows = [[0] * (2 + len(CUTS)) for _ in METHODS]
    for _ in range(BATCH):
        w = Watch()
        fixed = plugin = 1.
        times = [None] * len(METHODS)
        for i in range(1, PRE + POST + 1):
            p, y, c, miss = CASES[scene] if i > PRE else CASES["boundary"]
            if i <= PRE and scene != "boundary":
                p = .003
            x = rng.random() < p
            a = rng.random() < y and x
            b = rng.random() < c
            z = rng.random() >= miss and x
            signal = w.add(z, a, b)
            fixed *= 20. if z else .90 / .995
            plugin *= 20. if a else .90 / .995
            flags = (signal, w.risk, w.gap, fixed >= 50., plugin >= 50.)
            for k, flag in enumerate(flags):
                if flag and times[k] is None:
                    times[k] = i - PRE
        for row, t in zip(rows, times):
            if t is not None and t <= 0:
                row[0] += 1
            else:
                for j, cut in enumerate(CUTS, 1):
                    row[j] += int(t is not None and t <= cut)
                row[-1] += POST if t is None else t
    return scene, rows


def _restarts(seed):
    rng = Random(f"crest112/restarts/{seed}")
    counts = [0, 0]
    for _ in range(BATCH):
        hit = [False, False]
        for epoch in range(1, 9):
            w, reuse = Watch(epoch), Watch()
            for _ in range(96):
                x = rng.random() < .005
                y = rng.random() < .9 and x
                c = rng.random() < .9
                w.add(x, y, c)
                reuse.add(x, y, c)
            hit[0] |= w.risk or w.gap
            hit[1] |= reuse.risk or reuse.gap
        counts = [a + b for a, b in zip(counts, hit)]
    return counts


def run():
    result = {s: {m: [0] * (2 + len(CUTS)) for m in METHODS} for s in CASES}
    restarts = [0, 0]
    keys = range(REPS // BATCH)
    with ProcessPoolExecutor(max_workers=12) as e:
        for s, rows in e.map(_batch, [(s, k) for s in CASES for k in keys]):
            for m, r in zip(METHODS, rows):
                result[s][m] = [a + b for a, b in zip(result[s][m], r)]
        for r in e.map(_restarts, keys):
            restarts = [a + b for a, b in zip(restarts, r)]
    return dict(reps=REPS, pre=PRE, post=POST, cuts=CUTS, scenes=result,
                restarts=restarts, gap_first=Gap().limit,
                sufficient=[sufficient(PRE + 1, n) for n in CUTS])


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
