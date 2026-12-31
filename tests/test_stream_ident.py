"""对公开代理、未知混合和可识别性边界的精确核对。"""
from fractions import Fraction as F
from itertools import product
import unittest

from dav.stream_ident import (change_only, example, invert, replies, score,
                              second_round, variance)


class Identification(unittest.TestCase):
    def test_fractional_grid(self):
        grid = [F(i, 10) for i in range(11)]
        for p, theta in product(grid, repeat=2):
            r = replies(p, theta)
            self.assertEqual(sum(r.values()), 1)
            self.assertGreaterEqual(min(r.values()), 0)
            self.assertEqual(invert(r["change"], r["unsure"]), (p, p*theta))
            lo, hi = change_only(r["change"])
            self.assertLessEqual(lo, p)
            self.assertLessEqual(p, hi)
            expected = sum(q*score(k)[0]**2 for k, q in r.items()) - p**2
            self.assertEqual(variance(p, theta), expected)

    def test_independent_probability_rows_and_mixture(self):
        # 直接给出条件概率表，不调用 replies 生成输入。
        mixed = [(F(1, 4), (0, 60, 940)), (F(1, 2), (930, 58, 12)),
                 (F(1, 4), (460, 90, 450))]
        names = ("change", "unsure", "clear")
        means = tuple(sum(w*prob*score(event)[j]/1000
                          for w, row in mixed for event, prob in zip(names, row))
                      for j in (0, 1))
        self.assertEqual(means, (F(3, 4), F(1, 4)))

    def test_change_only_crosses_risk_threshold(self):
        x = example()
        lo, hi = x["identified_interval"]
        self.assertEqual((lo, hi), (F(1, 20), F(93, 920)))
        self.assertLess(lo, F(1, 10))
        self.assertGreater(hi, F(1, 10))
        a, b = x["endpoint_replies"]
        self.assertEqual(a["change"], b["change"])
        self.assertNotEqual(a["unsure"], b["unsure"])
        self.assertEqual(change_only(F(93, 100)), (1, 1))

    def test_same_first_round_but_distinct_execution_risks(self):
        x, y = second_round(0), second_round(1)
        self.assertEqual(x["first"], y["first"])
        self.assertEqual(x["pending_after_unsure"], F(29, 59))
        self.assertEqual(x["risk_after_clear_yes"], F(29, 2379))
        self.assertEqual(y["risk_after_clear_yes"], F(87, 275))
        self.assertGreater(x["second"]["change"], y["second"]["change"])

    def test_variance_and_no_clipping(self):
        self.assertEqual(variance(0, 1), F(31146900, 1441**2))
        self.assertEqual(example()["clean_n_for_se_001"], 149999)
        self.assertLess(score("clear")[0], 0)
        self.assertGreater(score("unsure")[0], 1)

    def test_model_and_sample_domains_differ(self):
        self.assertEqual(invert(1, 0), score("change"))
        for fn, args in ((replies, (-1, 0)), (replies, (0, 2)), (invert, (1, 1)),
                         (score, ("quit",)), (change_only, (F(94, 100),))):
            with self.assertRaises(ValueError):
                fn(*args)
