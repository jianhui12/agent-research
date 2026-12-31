from fractions import Fraction as F
from math import log

import pytest

from dav.renew_bound import LAM, RATE, limit, price
from dav.renew_reset import Restart
from dav.renew_spend import exact_upper


def _cold():
    b = Restart()
    while b.allowed():
        b.write()
    b.settle(b.batch(0), 0)
    assert b.n == b.closed == 554
    return b


def test_cold_start_and_long_clean_suffix():
    b = _cold()
    k, eta = b.target(64)
    assert k == 22 and eta == pytest.approx(.014)
    t = limit(b.n)-(1-RATE)*64-1e-8
    assert exact_upper(b.n, k, 0, 1)+log(200)/eta <= t
    assert exact_upper(b.n, k-1, 0, 1)+log(200)/eta > t
    plan = b.renew(k, eta)
    assert not b.allowed()
    b.settle(plan, 0)
    anchor = b.upper
    assert anchor == exact_upper(554, k, 0, 1)
    for _ in range(100):
        for _ in range(50):
            b.write()
        b.settle(b.batch(1), 0)
    assert b.n == 5554 and b.known == k+100
    assert b.upper == pytest.approx(anchor+log(200)/eta)
    assert b.bill == pytest.approx(eta*anchor)


def test_failed_review_and_nonzero_tolerance():
    b = _cold()
    k, eta = b.target(64)
    b.settle(b.renew(k, eta), k)
    assert not b.allowed() and b.rounds == 1
    k2, eta2 = b.target(64, 1)
    assert eta2 >= eta
    p = b.renew(k2, eta2)
    assert p.prior == k and p.m == 554-k
    b.settle(p, 1)
    assert b.bad == k+1 and b.known == k+k2
    assert b.upper <= k+exact_upper(554-k, k2, 1, 2)
    assert b.cash >= (1-RATE)*64
    with pytest.raises(ValueError):
        b.settle(p, 1)


def test_shared_future_draw_updates_old_and_new_processes():
    b = _cold()
    k, eta = b.target(64)
    b.settle(b.renew(k, eta), 0)
    old_bill = b._streams[0].bill
    new_bill = b.bill
    for _ in range(40):
        b.write()
    pending = b.batch(1)
    for _ in range(5):
        b.write()
    with pytest.raises(RuntimeError):
        b.renew(1, eta)
    b.settle(pending, 1)
    assert b.closed == b.n-5
    assert b._streams[0].bill == pytest.approx(old_bill+price(40, 1, LAM))
    assert b.bill == pytest.approx(new_bill+price(40, 1, eta))
    assert b.known == k+1 and b.bad == 1
    b.settle(b.batch(0), 0)
    assert b.bill == pytest.approx(new_bill+price(40, 1, eta)+5*eta)


def test_initial_cut_and_total_error_allocation():
    b = Restart()
    for _ in range(500):
        b.write()
    b.settle(b.batch(5), 0)
    assert b.upper == pytest.approx(-log(.03)/LAM)
    with pytest.raises(ValueError):
        b.target(0)
    for j in (1, 2, 8, 25):
        used = F(3, 100)+sum(F(2, 100*i*(i+1)) for i in range(1, j+1))
        assert used+F(2, 100*(j+1)) == F(1, 20)
