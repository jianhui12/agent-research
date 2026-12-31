from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from dav.renew_ident import bounds, crossing, example, service_cap


class RenewIdentification(TestCase):
    def test_prefix_is_stricter_than_terminal(self):
        p = F(1, 100)
        self.assertEqual(crossing(p, 2, F(1, 2)), p)
        self.assertGreater(crossing(p, 2, F(1, 2)), p**2)
        for r, c in product((0, F(1, 4), F(2, 3)), (0, F(1, 2), 1)):
            exact = F(0)
            for xs in product((0, 1), repeat=6):
                if any(sum(xs[:j]) > r*j+c for j in range(1, 7)):
                    exact += p**sum(xs)*(1-p)**(6-sum(xs))
            self.assertEqual(crossing(p, 6, r, c), exact)

    def test_external_probes_required_for_service(self):
        p, alpha, target = F(1, 100), F(1, 20), F(9, 10)
        self.assertEqual(crossing(p, 100), 1-(1-p)**100)
        self.assertLess(service_cap(p, 100, alpha), F(79, 1000))
        self.assertLess(service_cap(p, 100, alpha, probes=242), target)
        self.assertGreaterEqual(service_cap(p, 100, alpha, probes=243), target)
        self.assertEqual(example()["probes_for_90"], 243)
        self.assertEqual(service_cap(0, 100, alpha), 1)
        self.assertEqual(service_cap(1, 100, alpha), alpha)
        self.assertEqual(service_cap(1, 100, alpha, probes=1), 1)

    def test_sharp_bounds_against_all_unverified_truths(self):
        # 8 人中 3 人已复核，1 人真错，1 人已证实标签不符。
        observed = (0, 0, 0, 1, 1)
        for d0, d1, cap in product(range(4), range(3), range(1, 7)):
            rates = []
            for truth in product((0, 1), repeat=5):
                flips = {i for i in range(5) if observed[i] != truth[i]}
                allowed = set(range(d0)) | set(range(3, 3+d1))
                if flips <= allowed and len(flips)+1 <= cap:
                    rates.append(F(1+sum(truth), 8))
            result = bounds(F(1, 8), F(3, 8), F(2, 8), F(1, 8),
                            F(cap, 8), (F(d0, 8), F(d1, 8)))
            self.assertEqual(result, (min(rates), max(rates)))

    def test_selection_and_invalid_evidence(self):
        self.assertEqual(bounds(0, F(4, 5), 0), (0, F(4, 5)))
        self.assertEqual(bounds(F(1, 3), 0, 0), (F(1, 3),)*2)
        with self.assertRaises(ValueError):
            bounds(0, 1, 0, F(1, 10))
        with self.assertRaises(ValueError):
            bounds(0, 0, 0, F(1, 10), contamination=0)
        with self.assertRaises(ValueError):
            service_cap(F(1, 3), 10, F(1, 20), probes=-1)
