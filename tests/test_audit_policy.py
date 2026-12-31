import pytest

from dav.audit_policy import Policy, Service
from dav.audit_run import play, stream
from dav.audit_world import Law, World


def example(renew=True, checks=1, budget=9, missing=0.):
    a = Service(Policy("t"+str(checks), renew=renew), 10, 5, lambda: 0.)
    w = World(1, 113, Law((0., 1., 0., 0.), (0.,), 0., 0., 0., missing), budget)
    return a, play(a, w)


def test_repair_is_not_approval():
    a, t = example()
    assert t["success"] == t["audits"] == a.book.safe == 1
    assert t["offers"] == 2 and t["early"] and t["steps"] == 6
    for opts in (dict(renew=False), dict(budget=4), dict(missing=1.)):
        a, t = example(**opts)
        assert t["audits"] == 1 and not t["writes"] and a.book.hits == 1


def test_replaced_value_never_inherits_permission():
    a = Service(Policy("t1"), 4, 2, lambda: .4)
    a.begin()
    v = dict(values=(0,)*7, version=3, ticket=False, written=False, left=5, done=False)
    a.observe(v, "A", "yes", {})
    assert a.action(dict(v, ticket=True, left=4, values=(1,)*7)) == "S"


@pytest.mark.parametrize("mode", ("source", "t1", "t3", "binary", "neutral", "public"))
def test_unknown_sensitivity_and_hard_budgets(mode):
    for cap in (0, 15, 48):
        row = stream("zero", 15901, 256, Policy(mode), cap)
        assert row["audits"] <= cap and row["floor"] >= 0
        assert row["writes"] == row["success"]+row["wrong"]
        assert row["limited"] <= row["success"]
        assert row["stale"] == row["blocked"] == 0
        if not cap:
            assert row["writes"] <= 34
