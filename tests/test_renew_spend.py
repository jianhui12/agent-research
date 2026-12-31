from math import comb, log

import pytest

from dav.renew_bound import LAM, RATE, limit
from dav.renew_spend import Spending, exact_upper


def test_exact_discrete_coverage_and_endpoints():
    for n in range(1, 13):
        for k in range(n+1):
            for j in (1, 2, 5):
                u = [exact_upper(n, k, y, j) for y in range(k+1)]
                scale = 100*j*(j+1)
                for x in range(n+1):
                    counts = [comb(x, y)*comb(n-x, k-y) for y in range(k+1)]
                    miss = sum(c for c, top in zip(counts, u) if top < x)
                    assert scale*miss <= comb(n, k)
                    for y, top in enumerate(u):
                        assert (top < x) == (scale*sum(counts[:y+1]) <= comb(n, k))
    # 199 错时，抽一笔未命中恰为 1/200。第一轮排除该值，第二轮保留。
    assert exact_upper(200, 1, 0, 1) == 198
    assert exact_upper(200, 1, 0, 2) == 199
    assert exact_upper(50, 50, 7, 1) == 7


def _stopped():
    b = Spending()
    while b.allowed():
        b.write()
    b.settle(b.batch(0), 0)
    return b


@pytest.mark.parametrize("tolerance", [0, 1, 3])
def test_minimal_target_and_recovery(tolerance):
    b = _stopped()
    before = b.bill
    k, eta = b.target(120, tolerance)
    if tolerance == 0:
        assert (b.n, k) == (554, 4)
    ceiling = limit(b.n)-(1-RATE)*120-1e-8
    assert exact_upper(b.n, k, tolerance, 1) <= ceiling
    assert exact_upper(b.n, k-1, tolerance, 1) > ceiling
    plan = b.renew(k, eta)
    assert b.rounds == 1 and not b.allowed()
    with pytest.raises(RuntimeError):
        b.write()
    b.settle(plan, tolerance)
    assert b.lam == LAM and b.bill == before
    assert b.known == k and b.bad == tolerance
    for _ in range(120):
        b.write()
    with pytest.raises(ValueError):
        b.settle(plan, tolerance)


def test_failed_restart_spends_round_and_retains_known_truths():
    b = _stopped()
    k, eta = b.target(120)
    b.settle(b.renew(k, eta), k)
    assert not b.allowed()
    second = b.renew(b.n-b.known, eta)
    assert second.prior == k and b.rounds == 2
    b.settle(second, 0)
    assert b.upper == b.bad == k and b.known == b.n
    assert b.target(120) is None


def test_future_batch_keeps_original_process_and_uses_four_percent():
    b = Spending()
    for _ in range(500):
        b.write()
    plan = b.batch(5)
    for _ in range(10):
        b.write()
    with pytest.raises(RuntimeError):
        b.renew(2, LAM)
    b.settle(plan, 0)
    assert b.upper == pytest.approx(log(25)/LAM+10)
    b.settle(b.batch(0), 0)
    assert b.upper == pytest.approx(log(25)/LAM+10)
    assert b.closed == b.n == 510
    assert b.bill == pytest.approx(10*LAM)


def test_partial_deterministic_bound_and_invalid_inputs():
    b = Spending()
    for _ in range(20):
        b.write()
    b.settle(b.batch(3), 1)
    assert b.upper == 18
    with pytest.raises(ValueError):
        b.renew(18, LAM)
    with pytest.raises(ValueError):
        exact_upper(20, 3, 4, 1)
    with pytest.raises(ValueError):
        b.target(0)
