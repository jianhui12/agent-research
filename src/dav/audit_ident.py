"""时间来源、随机提示及历史抽查的识别例子。只使用有理数。"""
import json
from fractions import Fraction as F


def _prob(value):
    value = F(value)
    if not 0 <= value <= 1:
        raise ValueError("概率越界")
    return value


def origin(stamps):
    """每项偏离草稿的要求有一个生效时点，0 及以前为旧要求。"""
    stamps = tuple(stamps)
    old, new = any(t <= 0 for t in stamps), any(t > 0 for t in stamps)
    if old and new:
        return "both"
    return "old" if old else "new" if new else "neither"


def world(birth, disclose):
    """草稿值为 0，要求值为 1。两种世界只在生效时间上不同。"""
    if birth not in (-1, 1):
        raise ValueError("生效时点须为 -1 或 1")
    before, after = int(birth <= 0), int(birth <= 2)
    written = after if disclose else 0
    reply = ("change", "yes") if disclose else ("clear", "yes")
    return dict(history=(before, after), source=origin((birth,)),
                public=("clear", *reply, written), wrong=int(written != after))


def bounds(p0, p1):
    """提示使二元事件从无到有的比例，以及提示组阳性中的可归因比例。"""
    p0, p1 = _prob(p0), _prob(p1)
    lo, hi = max(F(0), p1-p0), min(p1, 1-p0)
    return dict(itt=p1-p0, induced=(lo, hi),
                attributable=(lo/p1, hi/p1) if p1 else None)


def coupling(p0, p1, induced):
    """按 (Y0,Y1) = 00,01,10,11 排列的联合质量。"""
    p0, p1, x = map(_prob, (p0, p1, induced))
    return tuple(map(_prob, (1-p0-x, x, p0-p1+x, p1-x)))


def estimate(rows):
    """每人一行 (抽中概率, 时间戳元组)。未抽中用 None，抽中且无要求用 ()。"""
    totals = dict.fromkeys(("old", "new", "both", "neither"), F(0))
    n = 0
    for inclusion, stamps in rows:
        n += 1
        pi = _prob(inclusion)
        if not pi:
            raise ValueError("需要正纳入概率")
        if stamps is not None:
            totals[origin(stamps)] += 1/pi
    if not n:
        raise ValueError("总体不能为空")
    return {k: value/n for k, value in totals.items()}


def example():
    p0, p1 = F(1, 4), F(3, 5)
    effect = bounds(p0, p1)
    return dict(worlds=[world(t, True) for t in (-1, 1)],
                effect=effect, endpoints=[coupling(p0, p1, x) for x in effect["induced"]],
                audit=estimate([(F(1, 2), (-1, 1)), (F(1, 2), None),
                                (F(1, 2), (-1,)), (F(1, 2), None)]))


if __name__ == "__main__":
    print(json.dumps(example(), default=str, sort_keys=True, separators=(",", ":")))
