"""写入后监视只用新批次报告。每次暂停都重新记入开启风险预算。"""
from math import log


class Stop:
    def __init__(self, fast=False):
        self.fast = fast
        self.clear(0)

    def clear(self, tick):
        self.start = tick
        self.score = 0.

    def feed(self, i, bad):
        if i < self.start:
            return False
        self.score = max(0., self.score+(log(.16/.008) if bad else log(.84/.992)))
        return self.score >= (2.9 if self.fast else 4.7)
