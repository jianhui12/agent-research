"""二状态模型预警，共享故障只影响路由。对候选批次的单次大额损失计算上尾均值。"""
from math import expm1, log1p


def upper_tail(p, net_bad, net_clean, mass=.1):
    if not (0 <= p <= 1 and net_clean <= net_bad and 0 < mass <= 1):
        raise ValueError("tail")
    return net_clean+min(1., p/mass)*(net_bad-net_clean)


class Filter:
    def __init__(self, adapt=True):
        self.adapt = adapt
        self.posterior = .004
        self.locked = False
        self.alarms = self.next = self.clean = 0

    def update(self, tick, hit):
        prior = .003+.977*self.posterior
        lo, hi = (.018, .31) if hit else (.982, .69)
        self.posterior = prior*hi/(prior*hi+(1-prior)*lo)
        if not self.locked and self.posterior >= .53:
            self.locked = True
            self.clean = 0
            self.next = tick+16
            self.alarms += 1

    def probe(self, tick, hit):
        self.update(tick, hit)
        self.clean = 0 if hit else self.clean+1
        self.next = tick+(96 if hit else 44)
        # 再放行需要新样本连续成功。原许可和旧复核事实不能替代它。
        if self.clean >= 14 and self.posterior <= .19:
            self.locked = False
            self.posterior = .004

    def size(self, cap, cash, lam):
        if not self.adapt:
            return cap
        # 每批一份外部记录，c 为命中时的风险费用。求满足尾均值约束的最大批次。
        q = .018+.292*self.posterior
        budget = max(8., .14*cash)
        weight = min(1., q/.1)
        max_unit = -expm1(-lam*budget/weight)/(-expm1(-lam))
        return min(cap, max(6, int(max_unit)))


def fresh_target(n, i, left, bank, detector):
    kappa = -expm1(-bank.lam)
    cap = min(max(1, int(.84/kappa)), max(8, round(.84*(n-i)/max(1, left))))
    return detector.size(cap, bank.cash, bank.lam)
