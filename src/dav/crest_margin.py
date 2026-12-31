"""v115。边际风险要求下一时隙的有理数对偶证书及在线构造。"""
from fractions import Fraction as Q
import json
from math import comb


def distribution(u, q):
    """若买完全部机会可得到的总交付量。实际策略不可预读。"""
    if type(u) is not int or u < 0 or not 0 < q <= 1:
        raise ValueError("opportunities")
    return tuple(comb(u, x)*q**x*(1-q)**(u-x) for x in range(u+1))


def thresholds(h, g, rate, lam, weak):
    """同一影子价格的左右策略，h 为较高门槛，g 为较低门槛。"""
    if not (h >= g >= 0 and 1 <= rate <= 2 and 0 <= lam <= 1):
        raise ValueError("domain")
    def count(limit, fee):
        n = 0
        while n < limit:
            v = lam*Q(2)**(g-n-1)
            if v < fee or (not weak and v == fee):
                break
            n += 1
        return n
    return count(h, rate-1), count(g, 1)


def expected(h, g, rate, mass, stop, floor):
    """给定一条策略的期望费用和低门槛一侧的归一化风险。"""
    if not 0 <= floor <= min(g, stop) <= stop <= h:
        raise ValueError("thresholds")
    cost = risk = Q(0)
    for x, p in enumerate(mass):
        k = min(x, stop)
        n = max(floor, k)
        cost += p*(h+(rate-1)*k+n-k)
        risk += p*Q(2)**(g-n)
    return cost, risk


def solve(history, live, slots, prob, price):
    """solve 的所有费用都是在健康参考下的期望费用。"""
    if any(type(x) is not int or x < 0 for x in (history, live)):
        raise ValueError("demand")
    q, c = Q(str(prob)), Q(str(price))
    if not 0 < q <= 1 or not q <= c <= 2*q:
        raise ValueError("kernel")
    h, g = max(history, live), min(history, live)
    mass = distribution(slots, q)
    r = c/q
    cuts = {Q(0), Q(1)}
    cuts.update(Q(2)**(n-g) for n in range(1, g+1))
    cuts.update((r-1)*Q(2)**(n-g) for n in range(1, h+1))
    for lam in sorted(x for x in cuts if x <= 1):
        right = thresholds(h, g, r, lam, True)
        rc, rs = expected(h, g, r, mass, *right)
        if rs <= 1:
            break
    left = thresholds(h, g, r, lam, False)
    lc, ls = expected(h, g, r, mass, *left)
    assert ls >= 1 >= rs
    alpha = (ls-1)/(ls-rs) if ls > rs else Q(0)
    value = (1-alpha)*lc + alpha*rc
    lower = lc + lam*(ls-1)
    assert lower == value == rc + lam*(rs-1)
    assert (1-alpha)*ls + alpha*rs == 1
    info = h+g-(2-r)*min(g, slots*q)
    conditional = h+g-(2-r)*sum(p*min(g, x) for x, p in enumerate(mass))
    assert info <= value <= conditional
    return dict(history=history, live=live, slots=slots, q=q, price=c,
                high="history" if history >= live else "live", lam=lam,
                left=left, right=right, left_risk=ls, right_risk=rs, p_right=alpha,
                information=info, dual=lower, marginal=value, conditional=conditional)


def execute(plan, rng, attempt):
    """健康路径核查调度。attempt() 仅在付费后返回是否交付，报告内容另作否决。"""
    alpha = plan["p_right"]
    pick = rng.randrange(alpha.denominator) < alpha.numerator
    stop, floor = plan["right" if pick else "left"]
    k = used = 0
    while k < stop and used < plan["slots"]:
        used += 1
        k += int(bool(attempt()))
    a, b = max(plan["history"], plan["live"]) - k, max(0, floor-k)
    if plan["high"] == "live":
        a, b = b, a
    return dict(attempts=used, delivered=k, history_private=a, live_private=b,
                cost=plan["price"]*used+a+b)


def two_slots():
    """历史 (0,2)、生效增量 (1,1)，第一时隙可以购买两次，末时隙只能私有补足。"""
    q, c = Q(1, 4), Q(3, 8)
    mass = distribution(2, q)
    early = late = cost = mean_use = Q(0)
    for x, p in enumerate(mass):
        private = 2-x
        early += p*Q(2)**(-x-private)
        late += p*Q(2)**(-private)
        cost += p*(2*c+2*private)
        mean_use += p*min(1, x)
    return dict(upper=cost, lower=4-(2-c/q)*min(2*q, 1),
                conditional=4-(2-c/q)*mean_use,
                history=early, first=early, last=late, miss=mass[2])


def main():
    cases = dict(equal=(3, 3, 4, ".75", "1.125"),
                 left_tie=(2, 1, 2, ".5", ".625"),
                 right_tie=(1, 2, 2, ".75", ".9375"),
                 expensive=(2, 1, 2, ".5", ".75"))
    return dict(single={key: solve(*case) for key, case in cases.items()},
                two=two_slots())


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, separators=(",", ":"), default=str))
