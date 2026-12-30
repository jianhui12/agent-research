"""冻结响应树的连续参数审计。"""
from fractions import Fraction as F
from unittest.mock import patch
from unittest import TestCase

from dav import revise_poly as poly
from dav.revise_eval import evaluate
from dav.revise_model import REGIMES


W = {"a": "W"}
S = {"a": "S"}


def ask(a, **edges):
    return {"a": a, "next": edges}


DIRECT = ask("A", yes=W)


def fixture_kernel(model, a, k, mute):
    if a == "A":
        return {"yes": 1.}
    if a == "P":
        return {"same": 1.}
    if a == "V" and k:
        return {"change": 1.}
    raise AssertionError("unexpected action")


def synthetic(tree, budget, initial=0):
    law = tuple(float(i == 2*initial) for i in range(8))
    with patch.object(poly, "prior", return_value=law), patch.object(poly, "kernel", fixture_kernel):
        return poly.probability(tree, "toy", 0, budget, exact=True)


class TestRevisePoly(TestCase):
    def test_zero_rate_matches_original_and_missing_branch_stops(self):
        verify = ask("V", clear=DIRECT, change=DIRECT)
        tree = ask("P", change=verify, same=ask("A", yes=W, change=verify))
        for m in REGIMES:
            for band in (0, 1):
                c = poly.probability(tree, m, band, 6)
                self.assertEqual(len(c), 7)
                self.assertAlmostEqual(c[0], evaluate(tree, m, band, 6)["success"], places=12)
                self.assertEqual(c[-1], 0.)
                self.assertTrue(all(0 <= x <= 1 for x in c))

    def test_first_second_and_capped_amendment(self):
        one = ask("A", yes=W, amend=DIRECT)
        two = ask("A", yes=W, amend=one)
        self.assertEqual(synthetic(DIRECT, 3), (1, F(2, 3), F(1, 3), 0))
        self.assertEqual(synthetic(one, 4), poly.elevate((1, 1, 0), 4, exact=True))
        self.assertEqual(synthetic(two, 5), (1,)*6)
        self.assertEqual(synthetic({"a": "A"}, 3), (0,)*4)

    def test_amend_does_not_resolve_hidden_item_change(self):
        tree = ask("A", yes=W, amend=DIRECT)
        self.assertEqual(synthetic(tree, 4, 1), (0,)*5)
        fixed = ask("A", yes=W, amend=ask("V", change=DIRECT))
        self.assertEqual(synthetic(fixed, 5, 1), poly.elevate((0, F(1, 2), 0), 5, exact=True))

    def test_interior_adversary_and_unseen_future_coins(self):
        # 成功分支分别贡献 (1-r)^2 与 r^2，其他事件缺失即停止。
        tree = ask("A", yes=ask("P", same=DIRECT), amend=ask("A", amend=DIRECT))
        coeffs = synthetic(tree, 5)
        self.assertEqual(coeffs, poly.elevate((1, 0, 1), 5, exact=True))
        self.assertEqual(poly.bounds(coeffs, 1), (.5, .5))
        self.assertEqual(poly.value(coeffs, F(1, 4)), .625)
        self.assertEqual(poly.value(coeffs, 0), poly.value(coeffs, 1))

    def test_exact_dyadic_grid_and_outward_rounding(self):
        # (1-r)^2/4 + r^2/2 的最小值为 1/6，在 r=1/3 取得。
        c = (F(1, 4), 0, F(1, 2))
        before = (-1., 2.)
        for depth in range(9):
            lo, hi = poly.bounds(c, depth)
            self.assertLessEqual(before[0], lo)
            self.assertLessEqual(lo, F(1, 6))
            self.assertLessEqual(F(1, 6), hi)
            self.assertLessEqual(hi, before[1])
            grid = [F(j, 2**depth) for j in range(2**depth+1)]
            witness = min((1-x)**2/4 + x*x/2 for x in grid)
            self.assertEqual(hi, witness)
            before = lo, hi
        lo, hi = poly.bounds((F(1, 3),))
        self.assertLessEqual(lo, F(1, 3))
        self.assertGreaterEqual(hi, F(1, 3))

    def test_invalid_branch_and_budget(self):
        for tree, budget in [(W, 4), (DIRECT, 2), (ask("A", amend=W), 5),
                             (ask("P", amend=S), 5), (ask("A", yes=DIRECT), 5),
                             (ask("V", clear=ask("P", same=W)), 5)]:
            with self.assertRaises(ValueError):
                synthetic(tree, budget)
        for fn, args in [(poly.value, ([1], 1.1)), (poly.bounds, ([], 0)),
                         (poly.bounds, ([float("nan")],)), (poly.bounds, ([1], -1)),
                         (poly.elevate, ((0, 1), 0))]:
            with self.assertRaises(ValueError):
                fn(*args)
