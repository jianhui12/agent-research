"""v91 受污染标签的部分识别与两类序贯保证的基础量。"""
from math import expm1, log, log1p
import json


def identified(q, s, f):
    """s 为条件检出下限，f 为误报上限。仅用于总体率，不把样本频率当真值。"""
    if not (0 <= q <= 1 and 0 <= s <= 1 and 0 <= f <= 1):
        raise ValueError("rates")
    return (max(0., (q-f)/(1-f)) if f < 1 else 0.,
            min(1., q/s) if s else 1.)


def channel(s, eta=1., alpha=.005):
    """从逐次灵敏度到已写历史的同时界，包含任意停止。"""
    if not (0 < s < 1 and 0 < eta <= 8 and 0 < alpha < 1):
        raise ValueError("channel")
    return -log1p(s*expm1(-eta))/eta, -log(alpha)/eta


def kld(a, b):
    if not 0 <= a <= 1 or not 0 < b < 1:
        raise ValueError("bernoulli")
    return (a*log(a/b) if a else 0.)+((1-a)*log((1-a)/(1-b)) if a < 1 else 0.)


def necessary(k, tau=.10, benign=.005, s=.75, f=.004, power=.90, delta=.02, pi=.5):
    if type(k) is not int or k < 1 or not (0 < delta < 1 and 0 < pi < 1 and 0 < power <= 1):
        raise ValueError("domain")
    allowed = min(1., -expm1(log1p(-delta)/k)/pi)
    bad, good = s*tau, f+(1-f)*benign
    if power <= allowed:
        need = 0.
    elif bad <= good:
        need = None
    else:
        need = kld(power, allowed)/kld(good, bad)
    return dict(allowed=allowed, good=good, bad=bad, samples=need)


if __name__ == "__main__":
    print(json.dumps(dict(examples=[identified(q, .75, .004) for q in (.015, .08)],
                          channel=channel(.85),
                          periods={k: necessary(k) for k in (1, 4, 16, 64, 256)}),
                     sort_keys=True, separators=(",", ":")))
