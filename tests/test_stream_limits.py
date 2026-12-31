"""核对获批快照层面的三个解析反例。策略不接收错配标签。"""
from copy import copy
from fractions import Fraction

from dav.stream_guard import DELTA, SENSITIVITY, SLOPE, START, Guard, charges
from dav.stream_math import study


def test_bad_window_after_structurally_correct_prefix():
    guard = Guard()
    prefix, window = 10_000, 128
    for _ in range(prefix):
        guard.structural(3)
    assert guard.balance == 675
    assert charges(.5)[0] < 3
    # 每次都检出给出最低余额，任何其他结果均不会触发上调。
    for _ in range(window):
        a = guard.quote(.5)
        assert a == .5
        guard.register(a, "change", .5)
    assert guard.balance > 291

    # 有写入就全错。对每个可能的写入量检查全流错率。
    assert 1 - Fraction(1, 2)**window > 1 - Fraction(1, 10**38)
    max_rate = max(Fraction(w, prefix+w) for w in range(window+1))
    assert max_rate == Fraction(128, 10_128) < Fraction(1264, 100_000)


def test_high_exit_breaks_default_count_bound():
    guard = Guard()
    n = study()["writes_for_ten_percent"]
    assert n == 2271
    # 首次检出前，未检出的抽查次数不影响后续报价。
    for _ in range(n):
        for event in ("quit", "clear", "unsure", "written"):
            a = guard.quote(.5)
            assert a == .5
            guard.register(a, event, .5)
    assert guard.paid == 0 and guard.writes == n
    assert 54.46 < guard.upper() < 54.47 < n

    q, s = Fraction(999, 1000), Fraction(str(SENSITIVITY))
    next_is_write = 1 / (1 + (1-q)*s)
    assert next_is_write == Fraction(50_000, 50_023)
    probability = next_is_write**n
    assert probability > Fraction(str(DELTA))
    assert round(1000*probability) == 352


def test_exit_charges_limit_even_correct_writes():
    n = study()["writes_for_ten_percent"]
    rho, start = Fraction(str(SLOPE)), Fraction(str(START))
    for q, cap, basis_points in ((Fraction(15, 100), Fraction(5000, 17), 1295),
                                 (Fraction(30, 100), Fraction(5000, 47), 468)):
        assert start/(q-rho) == cap
        assert round(10_000*cap/n) == basis_points
        guard = Guard(robust=True)
        # 构造不同余额，按真实记账规则分支计算单步条件期望。
        for requested in (0., .1, .5, .98, 1.)*10:
            a = guard.quote(requested)
            assert charges(a, robust=True)[1] >= (1-a)/a
            drift = 0.
            for event, prob in (("written", 1-a), ("quit", a*float(q)),
                                ("clear", a*(1-float(q)))):
                if prob:
                    branch = copy(guard)
                    branch.register(a, event, requested)
                    drift += prob*(branch.balance-guard.balance)
            assert drift <= -float(q-rho)*(1-a) + 1e-12
            guard.register(a, "quit", requested)
            assert guard.balance >= 0
