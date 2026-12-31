"""随机交付下的联合调度。只向策略披露已经购买的反馈。"""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import accumulate, product
import json
from math import comb, prod, sqrt

from .tide_joint import timed


@dataclass(frozen=True)
class Case:
    history: tuple   # 截止各时点累计需求
    starts: tuple    # 生效的当期需求增量
    slots: tuple     # 联合机会
    q: tuple         # 共同交付率
    price: tuple     # 按尝试付费
    ends: tuple      # 本期结束

    def __post_init__(self):
        n = len(self.history)
        if not n or any(len(v) != n for v in vars(self).values()):
            raise ValueError("length")
        if (any(type(x) is not int or x < 0 for v in (self.history, self.starts, self.slots)
                for x in v) or tuple(sorted(self.history)) != self.history):
            raise ValueError("demand")
        if any(type(x) is not bool for x in self.ends) or not self.ends[-1]:
            raise ValueError("period")
        for k in ("q", "price"):
            object.__setattr__(self, k, tuple(Q(str(x)) for x in getattr(self, k)))
        if any(not (0 < p <= 1 and p <= c <= 2*p)
               for p, c in zip(self.q, self.price)):
            raise ValueError("kernel")

    @property
    def base(self):
        return self.history[-1] + sum(self.starts)

    def earlier(self):
        """忽视生效时刻的对照，不能直接用作解锁依据。"""
        start = 0
        g = [0]*len(self.starts)
        for i, end in enumerate(self.ends):
            if end:
                g[start] = sum(self.starts[start:i+1])
                start = i+1
        return Case(self.history, tuple(g), self.slots, self.q, self.price, self.ends)


def matched(case, capacity):
    """潜在交付上限给定时的最大双侧使用数，也允许分数容量。"""
    if len(capacity) != len(case.starts) or min(capacity) < 0:
        raise ValueError("capacity")
    released = covered = deficit = 0
    for h, g, x, end in zip(case.history, case.starts, capacity, case.ends):
        add = min(released + g, x)
        covered += add
        released = 0 if end else released + g - add
        deficit = max(deficit, h - covered)
    return case.history[-1] - deficit


def lower(case, capacity=None):
    """已知容量的信息下界。默认使用平均交付量。"""
    ratios = [c/p for c, p in zip(case.price, case.q)]
    x = capacity if capacity is not None else [k*p for k, p in zip(case.slots, case.q)]
    if len(set(ratios)) == 1:
        return float(case.base - (2-ratios[0])*matched(case, x))
    return timed(case.history, case.starts, x, case.ends, cost=ratios)["cost"]


def optimal(case):
    """返回最小期望费用及在线动作函数 buy(i,k,h,b)。"""
    total = case.history[-1]
    actions = set()

    @lru_cache(None)
    def value(i, k, h, b):
        # 关闭本时隙时才补齐必须交付的私有证据。
        overdue = max(0, h - (total-case.history[i]))
        settle = b if case.ends[i] else 0
        stop = Q(overdue + settle)
        j = i+1
        if j < len(case.history):
            stop += value(j, case.slots[j], h-overdue, b-settle+case.starts[j])
        if k and h and b:
            p = case.q[i]
            use = (case.price[i] + p*value(i, k-1, h-1, b-1)
                   + (1-p)*value(i, k-1, h, b))
            if use < stop:
                actions.add((i, k, h, b))
                return use
        return stop

    cost = value(0, case.slots[0], total, case.starts[0])
    return cost, lambda i, k, h, b: (i, k, h, b) in actions


def replay(case, tape, buy, early=False):
    """按已披露的回报更新。提前配对的对照在每期末按真实缺口付费补查。"""
    total = h = case.history[-1]
    need = wrong_clock = attempts = repair = 0
    g = case.earlier().starts if early else case.starts
    cost = Q(0)
    for i, available in enumerate(case.slots):
        need += case.starts[i]
        wrong_clock += g[i]
        for j in range(available):
            if not buy(i, available-j, h, wrong_clock):
                break
            assert min(h, wrong_clock) > 0
            cost += case.price[i]
            attempts += 1
            if tape[i][j]:
                h -= 1
                wrong_clock -= 1
                need = max(0, need-1)
        extra = max(0, h - (total-case.history[i]))
        cost += extra
        h -= extra
        if case.ends[i]:
            assert need >= wrong_clock
            repair += need - wrong_clock
            cost += need
            need = wrong_clock = 0
    assert h == need == 0
    return cost, attempts, repair


def enumerate_case(case):
    """对小规模完全枚举，费用按原始核计算。预知交付量的下界独立计算。"""
    if sum(case.slots) > 14:
        raise ValueError("use small instance for exhaustive comparison")
    answer, buy = optimal(case)
    blind_cost, early = optimal(case.earlier())
    arms = {"optimal": (buy, False), "first": (lambda i, k, h, b: h*b > 0, False),
            "early": (early, True)}
    results = {name: [Q(0)]*4 for name in arms}
    distribution = {}
    cuts = list(accumulate((0,)+case.slots))
    for seq in product((0, 1), repeat=cuts[-1]):
        tape = tuple(seq[a:b] for a, b in zip(cuts, cuts[1:]))
        x = tuple(map(sum, tape))
        prob = prod(q**a*(1-q)**(k-a) for q, a, k in zip(case.q, x, case.slots))
        if not prob:
            continue
        distribution[x] = distribution.get(x, 0) + prob
        for name, (act, early_flag) in arms.items():
            cost, count, missing = replay(case, tape, act, early_flag)
            for j, v in enumerate((cost, count, missing, int(missing > 0))):
                results[name][j] += prob*v
    assert sum(distribution.values()) == 1
    assert results["optimal"][0] == answer
    assert results["early"][0] - results["early"][2] == blind_cost
    assert results["optimal"][2] == results["first"][2] == 0
    prophet = sum(float(p)*lower(case, x) for x, p in distribution.items())
    bound = lower(case)
    assert bound <= prophet+1e-8 and prophet <= float(answer)+1e-8
    assert answer <= min(r[0] for r in results.values())
    return dict(private=case.base, information=bound, revealed_capacity=prophet,
                nominal_early=float(blind_cost), exact=str(answer),
                gap=float(answer)-bound, ratio=float(answer)/bound if bound else None,
                tapes=2**cuts[-1], arms={k: list(map(float, v)) for k, v in results.items()})


def examples():
    # contact 表示单侧瓶颈。kink 表示两侧瓶颈随擦除切换。
    cases = dict(
        contact=Case((4,), (3,), (3,), (.75,), (1.125,), (True,)),
        kink=Case((3,), (3,), (4,), (.75,), (1.125,), (True,)),
        forecast=Case((0, 1), (1, 0), (1, 1), (1, .75), (1.5, .75), (False, True)),
        late=Case((2, 3, 4), (1, 0, 3), (3, 3, 1),
                  (.75, .75, .75), (1.125,)*3, (False, False, True)),
        variable=Case((0, 1, 3), (2, 0, 1), (2, 3, 3),
                      (.75, .875, .75), (1.375, 1, 1.125), (False, False, True)),
        restart=Case((0, 2, 2, 5), (2, 2, 1, 2), (3, 1, 2, 3),
                     (.75, .875, .75, .875), (1.375, 1, 1.125, 1),
                     (False, True, False, True)))
    return cases


def kink(m):
    """Bin(4m, 3/4) 在均值处的截断损失。"""
    mass = (comb(4*m, 3*m)*3**(3*m)) / (4**(4*m))
    lb = 4.5*m
    gap = .375*m*mass
    return [m, lb, lb+gap, gap, gap/lb, gap/sqrt(m)]


def main():
    return dict(cases={name: enumerate_case(case) for name, case in examples().items()},
                arms=["cost_after_repair", "attempts", "private_repair", "would_miss"],
                scale=["m", "information", "optimal", "gap", "relative_gap", "gap_sqrt"],
                kink=[kink(m) for m in (1, 4, 16, 64, 256, 1024, 4096)])


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, separators=(",", ":"), allow_nan=False))
