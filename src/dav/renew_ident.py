"""同源反馈下的恢复概率上限与部分外源复核的识别界。"""
from fractions import Fraction as F
import json


def _prob(value):
    value = F(value)
    if not 0 <= value <= 1:
        raise ValueError("概率或质量越界")
    return value


def crossing(rate, writes, slope=0, credit=0):
    """独立错单率 rate，前 writes 笔中曾有 B_j > slope*j+credit 的概率。"""
    p, r, c = _prob(rate), _prob(slope), F(credit)
    if type(writes) is not int or writes < 1 or c < 0:
        raise ValueError("笔数或初始余量非法")
    live = {0: F(1)}
    for j in range(1, writes+1):
        keep = {}
        for bad, mass in live.items():
            for x, weight in ((0, 1-p), (1, p)):
                if weight and bad+x <= r*j+c:
                    keep[bad+x] = keep.get(bad+x, F(0)) + mass*weight
        live = keep
        if not live:
            return F(1)
    return 1-sum(live.values())


def service_cap(rate, writes, delta, slope=0, credit=0, probes=0):
    """停写期复核至多 probes 位独立用户，复核者不进入后续写入。"""
    if type(probes) is not int or probes < 0:
        raise ValueError("复核名额非法")
    p, alpha = _prob(rate), _prob(delta)
    factor = (1-p)**probes * crossing(p, writes, slope, credit)
    return min(F(1), alpha/factor) if factor else F(1)


def bounds(bad_verified, unseen_clean, unseen_bad, disagreement=0,
           contamination=None, damaged=None):
    """所有输入是全体中的质量。damaged 给未核验两格中可疑集合的质量。"""
    b, u0, u1, h = map(_prob, (bad_verified, unseen_clean, unseen_bad, disagreement))
    verified = 1-u0-u1
    if max(b, h) > verified:
        raise ValueError("已核验质量不相容")
    d0, d1 = (u0, u1) if damaged is None else map(_prob, damaged)
    if d0 > u0 or d1 > u1:
        raise ValueError("受损范围超过未核验格")
    room = 1 if contamination is None else _prob(contamination)-h
    if room < 0:
        raise ValueError("已证实的分歧超过污染上限")
    return b+u1-min(d1, room), b+u1+min(d0, room)


def example():
    p, alpha = F(1, 100), F(1, 20)
    data = F(1, 100), F(76, 100), F(4, 100), F(1, 200)
    risk, probes = crossing(p, 100), 0
    while (1-p)**probes*F(9, 10)*risk > alpha:
        probes += 1
    return dict(cross_100=round(float(risk), 8),
                service_100=round(float(service_cap(p, 100, alpha)), 8),
                probes_for_90=probes,
                partial=bounds(*data), contaminated=bounds(*data, contamination=F(1, 50)),
                localized=bounds(*data, damaged=(F(2, 100), F(1, 100))))


if __name__ == "__main__":
    print(json.dumps(example(), default=str, sort_keys=True, separators=(",", ":")))
