"""用独立穷举和有理数验证二点模型，无需模型、随机种子或外部数据。"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from unittest import TestCase

from dav.revise_ident import example, first_hit, floor_risk, pooled


def dialogue(silent):
    # 两次公开修订 A→B→A。只有记账端知道最后是否还隐含一次 A→C。
    goal = "C" if silent else "A"
    visible = Counter()
    success = F(0)
    for hint, probability in [("same", F(2, 3)), ("unsure", F(1, 3))]:
        h = ("v0:A", "approved:0", "edit:1:B", "edit:2:A", "probe", hint)
        if hint == "unsure":
            visible[h+("stop",)] += probability
        else:
            visible[h+("offer:2:A", "approved:2", "write:2:A", "receipt")] += probability
            success += probability*(goal == "A")
    return visible, success


def _sequence_mass(bits):
    return F(4**sum(bits), 5**len(bits)), F(4**(len(bits)-sum(bits)), 5**len(bits))


class TestIdent(TestCase):
    def test_revision_can_be_silent_despite_fresh_approval(self):
        visible, good = dialogue(False)
        silent, bad = dialogue(True)
        self.assertEqual(visible, silent)
        self.assertEqual((good, bad), (F(2, 3), 0))

    def test_posterior_floor_and_infeasible_budget(self):
        for u in (F(1, 2), F(3, 4)):
            for k in range(6):
                p = floor_risk(k, u, F(4, 5))
                self.assertEqual(p, u/(u+(1-u)*4**k))
                for fn in (first_hit, pooled):
                    row = fn(k, u, F(1, 10), F(4, 5))
                    if row["coverage"]:
                        self.assertLessEqual(p, row["risk"])
                        self.assertLessEqual(row["risk"], F(1, 10))
                    else:
                        self.assertIsNone(row["risk"])
                        self.assertGreater(p, F(1, 10))

    def test_first_hit_is_the_union_of_safe_prefixes(self):
        # 枚举全串，再检查任意前缀，独立于实现中的路径计数。
        for k in range(7):
            for u in (F(1, 2), F(3, 4)):
                good = bad = F(0)
                for bits in product((0, 1), repeat=k):
                    for t in range(k+1):
                        x, y = _sequence_mass(bits[:t])
                        if u*y/((1-u)*x+u*y) <= F(1, 10):
                            x, y = _sequence_mass(bits)
                            good += (1-u)*x
                            bad += u*y
                            break
                actual = first_hit(k, u, F(1, 10), F(4, 5))
                self.assertEqual((actual["success"], actual["wrong"]), (good, bad))

    def test_pooled_bound_matches_fractional_vertices(self):
        # 两次核实、四个有序串，逐个任选一个边界串，其他串只取 0 或 1。
        laws = [_sequence_mass(z) for z in product((0, 1), repeat=2)]
        for u in (F(1, 4), F(1, 2), F(3, 4)):
            for e in (F(1, 10), F(1, 5), F(1, 3)):
                rows = [((1-u)*x, u*y) for x, y in laws]
                maximum = F(0)
                for j, (p, q) in enumerate(rows):
                    for bits in product((0, 1), repeat=3):
                        rest = list(zip(bits, rows[:j]+rows[j+1:]))
                        good = sum(z*x for z, (x, _) in rest)
                        bad = sum(z*y for z, (_, y) in rest)
                        cost = (1-e)*q - e*p
                        opts = [0, 1]
                        if cost:
                            opts.append((e*good-(1-e)*bad)/cost)
                        for x in opts:
                            g, b = good+p*x, bad+q*x
                            if 0 <= x <= 1 and b <= e*(g+b):
                                maximum = max(maximum, g)
                self.assertEqual(pooled(2, u, e, F(4, 5))["success"], maximum)

    def test_early_execution_and_two_risk_definitions(self):
        u, e, a = F(1, 2), F(1, 10), F(4, 5)
        prefix = first_hit(2, u, e, a)
        self.assertEqual(prefix["success"], F(8, 25))
        self.assertEqual(prefix, first_hit(3, u, e, a))
        self.assertGreater(prefix["success"], (1-u)*a**3)
        relaxed = pooled(2, u, e, a)
        self.assertEqual(relaxed["accepted_fraction"][1], F(7, 64))
        self.assertEqual(relaxed["success"], F(27, 80))
        self.assertEqual(relaxed["risk"], e)
        self.assertEqual(len(json.loads(json.dumps(example(), default=str))["rows"]), 10)

    def test_uninformative_perfect_and_invalid_channels(self):
        for fn in (first_hit, pooled):
            self.assertEqual(fn(5, F(1, 2), F(1, 10), F(1, 2))["coverage"], 0)
            self.assertEqual(fn(3, F(1, 4), 0, 1)["success"], F(3, 4))
            self.assertEqual(fn(0, F(1, 4), F(1, 4), 1)["coverage"], 1)
            self.assertEqual(fn(1, 1, F(1, 2), 1)["coverage"], 0)
            self.assertEqual(fn(0, 0, 0, 1)["coverage"], 1)
            for args in ((-1, 0, 0, 1), (1, -1, 0, 1), (0, 0, 2, 1), (1, 0, 1, 0)):
                with self.assertRaises(ValueError):
                    fn(*args)
