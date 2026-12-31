from fractions import Fraction as F
from itertools import product
import unittest

from dav.audit_ident import bounds, coupling, estimate, origin, world


class AuditIdentification(unittest.TestCase):
    def test_identical_observations_even_with_final_label(self):
        for disclose in (False, True):
            old, new = (world(t, disclose) for t in (-1, 1))
            self.assertEqual((old["source"], new["source"]), ("old", "new"))
            self.assertNotEqual(old["history"], new["history"])
            self.assertEqual(old["public"], new["public"])
            self.assertEqual(old["wrong"], new["wrong"])
            self.assertEqual(old["wrong"], int(not disclose))

    def test_sharp_bounds(self):
        for p0, p1 in product((F(i, 8) for i in range(9)), repeat=2):
            result = bounds(p0, p1)
            lo, hi = result["induced"]
            self.assertLessEqual(lo, hi)
            for x in (lo, (lo+hi)/2, hi):
                m00, m01, m10, m11 = coupling(p0, p1, x)
                self.assertEqual(m00+m01+m10+m11, 1)
                self.assertEqual((m10+m11, m01+m11), (p0, p1))
                self.assertEqual(m01-m10, result["itt"])
            for x in (lo-F(1, 100), hi+F(1, 100)):
                with self.assertRaises(ValueError):
                    coupling(p0, p1, x)
        self.assertIsNone(bounds(1, 0)["attributable"])
        self.assertEqual(bounds(F(1, 4), F(3, 5))["attributable"], (F(7, 12), 1))

    def test_one_audit_without_replacement(self):
        records = [(), (0,), (1,), (-2, 1)]
        probs = [F(k, 10) for k in (1, 2, 3, 4)]
        mean = {}
        for draw, p in enumerate(probs):
            est = estimate((pi, records[i] if draw == i else None)
                           for i, pi in enumerate(probs))
            for key, value in est.items():
                mean[key] = mean.get(key, 0) + p*value
        self.assertEqual(mean, dict.fromkeys(("neither", "old", "new", "both"), F(1, 4)))
        self.assertEqual(origin((-1, 0)), "old")
        self.assertEqual(origin((1, 2)), "new")
        for rows in ([], [(0, None)], [(F(3, 2), ())]):
            with self.assertRaises(ValueError):
                estimate(rows)
