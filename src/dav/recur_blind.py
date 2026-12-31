"""已付款的签收也会失真。二元变更字段，硬污染次数上限。"""
import json
from itertools import accumulate

from .recur_exact import Robust, _domain, _least, _loss


def _input(gaps, b, l, c, mode="blind"):
    if not gaps or any(type(x) is not int or x < 0 for x in gaps):
        raise ValueError("invalid gaps")
    k = len(gaps) - 1
    n = k + sum(gaps)
    _domain(n, k, b, l)
    if type(c) is not int or not 0 <= c <= k or mode not in ("blind", "both"):
        raise ValueError("invalid contamination")
    return n, k


def upper_profile(gaps, b, l, c, mode="blind"):
    """潜在带变换的上界。仅此函数要求非增间隔，绝不重排输入。"""
    n, k = _input(gaps, b, l, c, mode)
    if any(i < j for i, j in zip(gaps, gaps[1:])):
        raise ValueError("nonincreasing gaps required for the clean bound")
    p = tuple(accumulate(gaps, initial=0))
    ans = [0] * (c + 1)
    for h in range(min(c, l) + 1):
        for f in range(1 if mode == "blind" else c - h + 1):
            u = _loss(p, b + h + f, min(n, l - h + f))
            ans[h + f] = max(ans[h + f], h + f + min(l - h, u))
    return tuple(accumulate(ans, max))


def _push(old, weight, separator, b, c):
    # 状态为上一块是否选取、已用故障段、已选付费净位置。
    new = {}
    for (marked, segments, count), score in old.items():
        key = (0, segments, count)
        new[key] = max(score, new.get(key, -1))
        runs = segments + 1 - marked
        hits = count + separator
        if runs <= b and hits <= c:
            key = (1, runs, hits)
            new[key] = max(score + weight, new.get(key, -1))
    return new


def miss_profile(gaps, b, l, c):
    """至多 0..c 次共同漏报时，区间压缩给出的精确最坏总错数。"""
    n, k = _input(gaps, b, l, c)
    out = [0] * (c + 1)
    prefix = {(0, 0, 0): 0}
    rest = n - k
    for j, width in enumerate(gaps):
        if k - j <= l:
            tail = _push(prefix, rest, 0, b, c)
            for (_, _, count), score in tail.items():
                out[count] = max(out[count], min(l - k + j, score))
        if j < k:
            prefix = _push(_push(prefix, width, 0, b, c), 1, 1, b, c)
            rest -= width
    return tuple(accumulate(out, max))


def path_profile(gaps, b, l, c, mode="blind"):
    """逐时刻推演实际错段与响应。both 允许错误签收将正确值改错。"""
    n, k = _input(gaps, b, l, c, mode)
    ends = tuple(accumulate(gaps))
    states = {(0, 0, 0, 0, 0, 0): 0}
    for t in range(n):
        nxt = {}
        for (paid, clean, last, runs, length, flips), damage in states.items():
            buy = paid < k and t - paid == ends[clean]
            for x in (0, 1):
                r = runs + int(x > last)
                if r > b or length + x > l:
                    continue
                if not buy:
                    key = (paid, clean, x, r, length + x, flips)
                    nxt[key] = max(nxt.get(key, -1), damage + x)
                    continue
                noisy = flips < c and (mode == "both" or x == 1)
                for fault in range(1 + int(noisy)):
                    signal = x ^ fault
                    neg = clean + 1 - signal if paid + 1 < k else 0
                    key = (paid + 1, neg, x, r, length + x, flips + fault)
                    nxt[key] = max(nxt.get(key, -1), damage + fault)
        states = nxt
    out = [0] * (c + 1)
    for (paid, _, _, _, _, count), damage in states.items():
        assert paid == k
        out[count] = max(out[count], damage)
    return tuple(accumulate(out, max))


def single(n, k, l, c):
    """单段共同漏报的最优值与达到它的一组间隔。"""
    _domain(n, k, 1, l)
    if type(c) is not int or not 0 <= c <= k:
        raise ValueError("invalid contamination")
    u = n - k

    def possible(m):
        q = k - l + m + 1
        return q > c and m >= c and u <= ((q + 1 + c) // (c + 1)) * (m - c)

    m = _least(min(l, u + c), possible)
    if m == min(l, u + c):
        return m, (u,) + (0,) * k
    g = [0] * (k + 1)
    for i in range(0, k + 1, c + 1):
        g[i] = min(m - c, u)
        u -= g[i]
    assert not u
    return m, tuple(g)


def trial():
    n, k, top, l, c = 48, 24, 8, 16, 6
    z = Robust(n, k, top, l)
    rows = []
    for b in (1, 2, 4, 8):
        pure = miss_profile(z.gaps, b, l, c)
        assert path_profile(z.gaps, b, l, c) == pure
        both = path_profile(z.gaps, b, l, c, "both")
        hi = upper_profile(z.gaps, b, l, c)
        two = upper_profile(z.gaps, b, l, c, "both")
        assert pure[0] == both[0] == z.curve[b - 1]
        assert all(a <= h and a <= d <= t for a, d, h, t in zip(pure, both, hi, two))
        rows.append(dict(b=b, blind=pure, both=both, upper_blind=hi, upper_both=two))
    opt = []
    for budget in range(c + 1):
        m, g = single(n, k, l, budget)
        assert miss_profile(g, 1, l, budget)[-1] == m
        opt.append(m)
    return dict(params=[n, k, top, l, c], robust=rows, optimal_single=opt,
                before_sort=miss_profile((2, 0, 2, 0), 1, 4, 1)[1],
                after_sort=miss_profile((2, 2, 0, 0), 1, 4, 1)[1])


if __name__ == "__main__":
    print(json.dumps(trial(), sort_keys=True, separators=(",", ":")))
