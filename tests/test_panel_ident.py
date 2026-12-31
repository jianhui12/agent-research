from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from dav.panel_ident import bounds, example, miss_finite, miss_iid, summary, worlds


class PanelIdentification(TestCase):
    def test_indistinguishable_panels(self):
        w, x, y = worlds()
        a, b = summary(w, x), summary(w, y)
        for record in (a, b):
            self.assertEqual(record["prevalence"], F(99, 100))
            self.assertEqual(record["accuracy"], (F(99, 100),)*2)
        self.assertEqual((a["pass_risk"], b["pass_risk"]), (0, 1))
        self.assertEqual(example()["interval"], (0, 1))
        self.assertEqual(example()["partial"], (F(1, 5), F(3, 5)))

    def test_bounds_against_all_small_tables(self):
        sizes = (3, 2, 1, 2)
        w = tuple(F(n, 8) for n in sizes)
        bad, good = (F(1, 8), 0, 0, 0), (0, F(1, 8), 0, 0)
        groups = {}
        for counts in product(*(range(n+1) for n in sizes)):
            if counts[0] < 1 or counts[1] > 1:
                continue
            stats = summary(w, [F(n, 8) for n in counts])
            m, a = stats["prevalence"], stats["accuracy"]
            for key in ((None, None), (m, None), (m, a)):
                groups.setdefault(key, []).append(stats["pass_risk"])
        for (m, a), values in groups.items():
            self.assertEqual(bounds(w, m, bad, good, a), (min(values), max(values)))

    def test_rare_blind_spot(self):
        delta = F(1, 20)
        for rate, n in ((F(1, 200), 598), (F(1, 20), 59)):
            self.assertGreater(miss_iid(rate, n-1), delta)
            self.assertLessEqual(miss_iid(rate, n), delta)
        self.assertEqual(miss_finite(200, 1, 10), F(19, 20))
        self.assertGreater(miss_finite(200, 1, 189), delta)
        self.assertEqual(miss_finite(200, 1, 190), delta)
        self.assertEqual(miss_finite(200, 1, 200), 0)

    def test_incompatible_evidence(self):
        w, x, _ = worlds()
        with self.assertRaises(ValueError):
            bounds(w, 0, bad=x)
        with self.assertRaises(ValueError):
            bounds(w, 1, accuracy=(1, 1))
        with self.assertRaises(ValueError):
            bounds((0, 0, 0, 1))
        with self.assertRaises(ValueError):
            miss_finite(20, 1, 21)
