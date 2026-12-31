"""两个只读判决下，原快照错配率的锐界。格序固定为 00、01、10、11。"""
from fractions import Fraction as F
from math import comb
import json


ZERO = (0, 0, 0, 0)


def _vector(values, n=4):
    v = tuple(map(F, values))
    if len(v) != n or any(x < 0 or x > 1 for x in v):
        raise ValueError("概率向量非法")
    return v


def worlds():
    """相同判决质量，各格错配质量不同。分母均为全部快照数。"""
    def parts(*counts):
        return tuple(F(n, 200) for n in counts)
    return parts(1, 1, 1, 197), parts(0, 1, 1, 196), parts(1, 0, 0, 197)


def summary(mass, bad):
    w, x = _vector(mass), _vector(bad)
    if sum(w) != 1 or not w[0] or any(a > b for a, b in zip(x, w)):
        raise ValueError("联合分布非法或无一致放行")
    acc = tuple(sum(x[j] if j & bit else w[j]-x[j] for j in range(4))
                for bit in (2, 1))
    return dict(prevalence=sum(x), accuracy=acc, pass_risk=x[0]/w[0])


def bounds(mass, prevalence=None, bad=ZERO, good=ZERO, accuracy=None):
    """bad、good 为各格已经核定的错、对质量。无随机缺失假设。"""
    w, lo, clean = map(_vector, (mass, bad, good))
    hi = tuple(v-c for v, c in zip(w, clean))
    if sum(w) != 1 or not w[0] or any(a > b for a, b in zip(lo, hi)):
        raise ValueError("判决或金标质量非法")
    left, right = lo[0], hi[0]
    if prevalence is not None:
        m = F(prevalence)
        left = max(left, m-sum(hi[1:]))
        right = min(right, m-sum(lo[1:]))
        if accuracy is not None:
            a, b = _vector(accuracy, 2)
            h = (w[0]+w[1]+m-a)/2
            k = (w[0]+w[2]+m-b)/2
            left = max(left, h-hi[1], k-hi[2], lo[3]-m+h+k)
            right = min(right, h-lo[1], k-lo[2], hi[3]-m+h+k)
    elif accuracy is not None:
        raise ValueError("使用两项边际准确率时还需提供总体错配率")
    if left > right:
        raise ValueError("金标与已知边际不相容")
    return left/w[0], right/w[0]


def miss_iid(rate, n):
    """独立等概率抽查 n 次均未发现共同漏检。"""
    if not 0 <= F(rate) <= 1 or type(n) is not int or n < 0:
        raise ValueError("抽样参数非法")
    return (1-F(rate))**n


def miss_finite(total, hidden, n):
    """有限总体等概率不放回。"""
    if (any(type(x) is not int for x in (total, hidden, n))
            or not 0 <= hidden <= total or not 0 <= n <= total):
        raise ValueError("有限总体参数非法")
    return F(comb(total-hidden, n), comb(total, n))


def example():
    w, x, y = worlds()
    a, b = summary(w, x), summary(w, y)
    return dict(mass=w, worlds=(a, b),
                interval=bounds(w, a["prevalence"], accuracy=a["accuracy"]),
                partial=bounds(w, bad=(F(1, 1000), 0, 0, 0),
                               good=(F(2, 1000), 0, 0, 0)),
                miss_in_10_of_200=miss_finite(200, 1, 10))


if __name__ == "__main__":
    print(json.dumps(example(), default=str, sort_keys=True, separators=(",", ":")))
